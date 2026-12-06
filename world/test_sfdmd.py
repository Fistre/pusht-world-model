import copy

import numpy as np
import torch

from .anchored_sfdmd import apply_balanced_encoder_anchor, compute_clean_encoder_anchor_loss
from .bi_model import BidirectionalPairDynamics
from .cd import consistency_fn, teacher_ode_step
from .distill import align_student_time_boundary
from .model import ImageDynamics
from .sfdmd import (
    MODES,
    build_predecessor_table,
    denoise_nfe,
    generate_sgf_window,
    measure_role_gradient_conflict,
    sample_rollout_chains,
    sfdmd_student_loss,
)


class _DummyReplay:
    def __init__(self):
        self.episode = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
        self.tick = np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int64)
        self.obs = np.array([0, 1, 2, 3, 10, 11, 12], dtype=np.int64)
        self.nxt = np.array([1, 2, 3, 4, 11, 12, 13], dtype=np.int64)
        self.terminal = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.uint8)
        self.truncated = np.zeros(7, dtype=np.uint8)
        self.actions = np.linspace(-0.4, 0.4, 14, dtype=np.float32).reshape(7, 2)
        torch.manual_seed(11)
        self._frames = torch.randn(16, 16, 28, 28)

    def images(self, ids, device):
        return self._frames[torch.as_tensor(ids, dtype=torch.long)].to(device)


def test_bidirectional_pair_warmstart_and_gradients():
    torch.manual_seed(5)
    causal = ImageDynamics(64, 2, 2)
    bi = BidirectionalPairDynamics(64, 2, 2)
    info = bi.load_from_causal_fm(causal.state_dict())
    assert len(info["fresh"]) == 4 and all(k.startswith("pre_controls.") for k in info["fresh"])

    z0 = torch.randn(2, 16, 28, 28)
    z1 = torch.randn_like(z0)
    t = torch.tensor([0.25, 0.75])
    a = torch.randn(2, 1, 2)
    v0, v1 = bi.velocity_pair(z0, z1, t, a)
    (v0.square().mean() + v1.square().mean()).backward()
    assert bi.layers[0].qkv.weight.grad is not None
    assert bi.pre_controls[2].weight.grad is not None


def test_denoise_nfe_boundary_avoids_t0_kv_shift():
    torch.manual_seed(7)
    raw = ImageDynamics(64, 2, 2).eval()
    aligned = copy.deepcopy(raw).eval()
    align_student_time_boundary(aligned, raw)

    z = torch.randn(2, 16, 28, 28)
    a = torch.randn(2, 1, 2)
    eps = torch.randn_like(z)
    kv_raw, _ = raw.context(z)
    kv_aligned, _ = aligned.context(z)

    # `align_student_time_boundary` shifts t=0 context KVs on shared weights, whereas `denoise_nfe` does not.
    assert max((kr - ka).abs().max().item() for (kr, _), (ka, _) in zip(kv_raw, kv_aligned)) > 1e-4
    assert torch.allclose(denoise_nfe(raw, kv_raw, a, eps, nfe=1), aligned.generate(kv_raw, a, eps), atol=1e-5)


def test_sfdmd_and_sgf_plus_step0_equivalence_and_grad_routing():
    torch.manual_seed(13)
    replay = _DummyReplay()
    pred = build_predecessor_table(replay)
    chains, m_eff = sample_rollout_chains(np.array([0, 3, 6]), np.array([0, 3, 2]), pred)
    assert m_eff.tolist() == [0, 3, 2]

    base = ImageDynamics(64, 2, 2)
    max_m = chains.shape[1] - 1
    eps_bank = {f"pre_{c}": torch.randn(3, 16, 28, 28) for c in range(max(0, max_m - 1))}
    eps_bank["w0"] = torch.randn(3, 16, 28, 28)
    eps_bank["w1"] = torch.randn(3, 16, 28, 28)

    outs = {}
    for mode in MODES:
        ctx = copy.deepcopy(base).eval()
        den = ctx if mode in ("sf_shared_detach", "sgf_shared_grad") else copy.deepcopy(base).eval()
        outs[mode] = generate_sgf_window(mode, ctx, den, replay, chains, m_eff, "cpu", nfe=1, for_training=False, eps_bank=eps_bank)[:2]
    for mode in MODES[1:]:
        assert torch.allclose(outs[mode][0], outs["sf_frozen_ctx"][0], atol=1e-6)
        assert torch.allclose(outs[mode][1], outs["sf_frozen_ctx"][1], atol=1e-6)

    # `sgf_plus`: `w1` loss updates both `ctx` and `den` Linear weights while keeping `w0` latent detached.
    ctx_p = copy.deepcopy(base).train().requires_grad_(True)
    den_p = copy.deepcopy(base).train().requires_grad_(True)
    eb = {k: v.clone() for k, v in eps_bank.items()}
    eb["w0"].requires_grad_(True)
    w0, w1, a_win = generate_sgf_window("sgf_plus", ctx_p, den_p, replay, chains, m_eff, "cpu", nfe=1, for_training=True, eps_bank=eb)
    w1.square().mean().backward()
    assert ctx_p.layers[0].qkv.weight.grad is not None and ctx_p.layers[0].qkv.weight.grad.norm() > 0
    assert den_p.layers[0].qkv.weight.grad is not None and den_p.layers[0].qkv.weight.grad.norm() > 0
    assert eb["w0"].grad is None or eb["w0"].grad.abs().max().item() == 0.0

    bi_t = BidirectionalPairDynamics(64, 2, 2).eval()
    bi_f = BidirectionalPairDynamics(64, 2, 2).eval()
    for p in bi_f.parameters():
        p.data.normal_(0, 0.02)
    conf = measure_role_gradient_conflict(den_p, ctx_p, bi_t, bi_f, replay, chains, m_eff, "cpu", nfe=1)
    assert -1.0 <= conf["attn_cos"] <= 1.0 and 0.0 <= conf["attn_angle_deg"] <= 180.0
    loss, _, _ = sfdmd_student_loss(bi_t, bi_f, w0.detach().requires_grad_(True), w1.detach().requires_grad_(True), a_win, m_eff)
    assert torch.isfinite(loss)


def test_consistency_distillation_boundary_and_ode_step():
    torch.manual_seed(17)
    net = ImageDynamics(64, 2, 2).eval()
    z0 = torch.randn(2, 16, 28, 28)
    x_s = torch.randn_like(z0)
    a = torch.randn(2, 1, 2)
    kv, _ = net.context(z0)

    # Exact s=0 boundary condition and s=1 equivalence to `generate`.
    f0 = consistency_fn(net, kv, x_s, torch.zeros(2), a)
    assert torch.allclose(f0, x_s, atol=1e-6)
    f1 = consistency_fn(net, kv, x_s, torch.ones(2), a)
    assert torch.allclose(f1, net.generate(kv, a, x_s), atol=1e-6)

    x_lo = teacher_ode_step(net, kv, x_s, torch.full((2,), 0.75), torch.full((2,), 0.50), a, substeps=2)
    assert x_lo.shape == x_s.shape and torch.isfinite(x_lo).all()


def test_clean_encoder_anchor_losses_and_gradient_cap():
    torch.manual_seed(23)
    frozen_teacher = ImageDynamics(64, 2, 2).eval().requires_grad_(False)
    ctx = copy.deepcopy(frozen_teacher).train().requires_grad_(True)
    den = copy.deepcopy(frozen_teacher).train().requires_grad_(True)
    z0 = torch.randn(2, 16, 28, 28)
    z1 = torch.randn_like(z0)
    a0 = torch.randn(2, 1, 2)

    # At exact initialization (`ctx == frozen_teacher`), `kv_norm` and `func_fm` must be exactly zero.
    assert compute_clean_encoder_anchor_loss("kv_norm", ctx, frozen_teacher, z0, z1, a0, "cpu").item() < 1e-12
    assert compute_clean_encoder_anchor_loss("func_fm", ctx, frozen_teacher, z0, z1, a0, "cpu").item() < 1e-12

    # Perturb `ctx` so anchor gradient is non-zero, seed a small SGF+ gradient, and verify both cap and spring regimes.
    with torch.no_grad():
        for p in ctx.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ctx_params = list(ctx.parameters())
    for p in ctx_params:
        p.grad = 1e-6 * torch.randn_like(p)
    sgf_norm = torch.cat([p.grad.flatten() for p in ctx_params]).norm().item()

    for mode in ("kv_norm", "gt_fm", "func_fm"):
        saved = [p.grad.clone() for p in ctx_params]
        stats = apply_balanced_encoder_anchor(
            anchor_mode=mode,
            anchor_lambda=1e6,
            anchor_max_ratio=0.5,
            ctx_net=ctx,
            ctx_params=ctx_params,
            frozen_teacher=frozen_teacher,
            z0_clean=z0,
            z1_clean=z1,
            a0_clean=a0,
            device="cpu",
        )
        added = torch.cat([(p.grad - g0).flatten() for p, g0 in zip(ctx_params, saved)]).norm().item()
        assert abs(added - 0.5 * sgf_norm) <= 1e-5 * max(1.0, sgf_norm)
        assert stats["anchor_loss"] > 0.0
        for p in den.parameters():
            assert p.grad is None
        for p, g0 in zip(ctx_params, saved):
            p.grad = g0

