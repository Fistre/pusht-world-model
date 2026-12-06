"""Windowed 2-frame Self-Forcing DMD (SF-DMD) and Role-Separated SGF+ world-model distillation."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from .bi_model import BidirectionalPairDynamics
from .distill import TEACHER_T_MAX, sample_shifted_tau
from .distributed import ResidentReplay
from .model import Coverage, IDM, ImageDynamics
from .paths import AUX, DATA
from .train import corrupt, frozen, load


MODES = ("sf_frozen_ctx", "sf_shared_detach", "sgf_shared_grad", "sgf_plus")


def build_predecessor_table(replay) -> np.ndarray:
    """Return `pred[row]` giving the immediate contiguous same-episode predecessor row, or -1."""
    n = len(replay.obs)
    order = np.lexsort((replay.tick, replay.episode))
    a, b = order[:-1], order[1:]
    link = (
        (replay.episode[a] == replay.episode[b])
        & (replay.tick[a] + 1 == replay.tick[b])
        & (replay.nxt[a] == replay.obs[b])
        & ~replay.terminal[a].astype(bool)
        & ~replay.truncated[a].astype(bool)
    )
    pred = np.full(n, -1, dtype=np.int64)
    pred[b[link]] = a[link]
    return pred


def sample_rollout_chains(
    target_rows: np.ndarray,
    desired_k: np.ndarray,
    pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk backward up to `desired_k[b]` contiguous steps from each `target_rows[b]`."""
    bsz = len(target_rows)
    max_k = int(desired_k.max()) if bsz else 0
    history = [target_rows.astype(np.int64, copy=True)]
    cur = history[0].copy()
    m_eff = np.zeros(bsz, dtype=np.int64)
    for step_back in range(1, max_k + 1):
        p = pred[cur]
        can_step = (step_back <= desired_k) & (p >= 0)
        cur = np.where(can_step, p, cur)
        m_eff += can_step.astype(np.int64)
        history.append(cur.copy())
    max_m = int(m_eff.max()) if bsz else 0
    chains = np.stack(history[: max_m + 1][::-1], axis=1)
    return chains, m_eff


def sample_tau(batch_size: int, device: torch.device | str, schedule: str = "uniform") -> torch.Tensor:
    if schedule == "uniform":
        return torch.rand((batch_size, 1, 1, 1), device=device) * 0.96 + 0.02
    return sample_shifted_tau(batch_size, device)


def denoise_nfe(
    net: ImageDynamics,
    kv: list[tuple[torch.Tensor, torch.Tensor]],
    action: torch.Tensor,
    noise: torch.Tensor,
    nfe: int = 1,
    t_max: float = TEACHER_T_MAX,
) -> torch.Tensor:
    """Query `net.velocity` at exact `t_max=0.98` without shifting `time[-1].bias` at `t=0`."""
    bsz = len(noise)
    if nfe == 1:
        return noise - net.velocity(kv, noise, noise.new_full((bsz,), t_max), action)
    if nfe == 2:
        t0 = noise.new_full((bsz,), t_max)
        mid = noise - 0.5 * net.velocity(kv, noise, t0, action)
        t1 = noise.new_full((bsz,), 0.5 * t_max)
        return mid - 0.5 * net.velocity(kv, mid, t1, action)
    raise ValueError(f"Unsupported nfe={nfe}; expected 1 or 2")


def generate_sgf_window(
    mode: str,
    ctx_net: ImageDynamics,
    denoise_net: ImageDynamics,
    data,
    chains: np.ndarray,
    m_eff: np.ndarray,
    device: str | torch.device,
    nfe: int = 1,
    for_training: bool = True,
    eps_bank: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-pass self-forced window generator for `sf_frozen_ctx`, `sf_shared_detach`, `sgf_shared_grad`, and `sgf_plus`."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")

    bsz, width = chains.shape
    max_m = width - 1
    start_col = max_m - m_eff
    start_rows = chains[np.arange(bsz), start_col]
    z_init = data.images(data.obs[start_rows], device)
    all_actions = torch.from_numpy(data.actions[chains]).to(device=device, dtype=torch.float32)

    # Isolate Pass-1 `no_grad` autocast block from Pass-2 so cached bf16 Linear/Conv3d weights
    # never carry `requires_grad=False` into Pass-2 (`pytorch#65766`).
    use_amp = "cuda" in str(device)
    cur_z = torch.empty_like(z_init)
    if max_m >= 1:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=True):
            for col in range(max_m - 1):
                just_started = start_col == col
                if np.any(just_started):
                    idx_js = torch.as_tensor(np.flatnonzero(just_started), device=device)
                    cur_z.index_copy_(0, idx_js, z_init.index_select(0, idx_js))
                active_np = np.flatnonzero(start_col <= col)
                if len(active_np):
                    idx_act = torch.as_tensor(active_np, device=device)
                    z_sub = cur_z.index_select(0, idx_act)
                    a_sub = all_actions.index_select(0, idx_act)[:, col : col + 1]
                    noise = (
                        eps_bank[f"pre_{col}"].index_select(0, idx_act)
                        if eps_bank is not None
                        else torch.randn_like(z_sub)
                    )
                    kv_sub, _ = ctx_net.context(z_sub)
                    z_next = denoise_nfe(denoise_net, kv_sub, a_sub, noise, nfe=nfe)
                    cur_z.index_copy_(0, idx_act, z_next)
            just_one = start_col == (max_m - 1)
            if np.any(just_one):
                idx_one = torch.as_tensor(np.flatnonzero(just_one), device=device)
                cur_z.index_copy_(0, idx_one, z_init.index_select(0, idx_one))

    want_ctx_grad = for_training and mode in ("sgf_shared_grad", "sgf_plus")

    pos_np = np.flatnonzero(m_eff >= 1)
    if len(pos_np) == 0:
        w0 = z_init.detach()
    else:
        idx_pos = torch.as_tensor(pos_np, device=device)
        z_prev = cur_z.index_select(0, idx_pos).detach()
        a_prev = all_actions.index_select(0, idx_pos)[:, max_m - 1 : max_m]
        eps0 = eps_bank["w0"].index_select(0, idx_pos) if eps_bank is not None else torch.randn_like(z_prev)
        with (torch.enable_grad() if want_ctx_grad else torch.no_grad()), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False
        ):
            kv_prev, _ = ctx_net.context(z_prev)
        with (torch.enable_grad() if for_training else torch.no_grad()), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False
        ):
            w0_pos = denoise_nfe(denoise_net, kv_prev, a_prev, eps0, nfe=nfe)
        if len(pos_np) == bsz:
            w0 = w0_pos
        else:
            w0 = z_init.detach().clone().index_copy(0, idx_pos, w0_pos)

    a_win = all_actions[:, max_m : max_m + 1]
    eps1 = eps_bank["w1"] if eps_bank is not None else torch.randn_like(w0)
    w0_sg = w0.detach()
    with (torch.enable_grad() if want_ctx_grad else torch.no_grad()), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False
    ):
        kv_w0, _ = ctx_net.context(w0_sg)
    with (torch.enable_grad() if for_training else torch.no_grad()), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False
    ):
        w1 = denoise_nfe(denoise_net, kv_w0, a_win, eps1, nfe=nfe)

    return w0, w1, a_win


def fake_bi_loss(
    bi_fake: BidirectionalPairDynamics,
    w0: torch.Tensor,
    w1: torch.Tensor,
    a_win: torch.Tensor,
    tau_schedule: str = "uniform",
) -> torch.Tensor:
    tau = sample_tau(len(w0), w0.device, tau_schedule)
    eta0, eta1 = torch.randn_like(w0), torch.randn_like(w1)
    w0_d, w1_d = w0.detach(), w1.detach()
    v0, v1 = bi_fake.velocity_pair(torch.lerp(w0_d, eta0, tau), torch.lerp(w1_d, eta1, tau), tau.flatten(), a_win)
    return 0.5 * (F.mse_loss(v0, eta0 - w0_d) + F.mse_loss(v1, eta1 - w1_d))


def sfdmd_student_loss(
    bi_teacher: BidirectionalPairDynamics,
    bi_fake: BidirectionalPairDynamics,
    w0: torch.Tensor,
    w1: torch.Tensor,
    a_win: torch.Tensor,
    m_eff: np.ndarray,
    tau_schedule: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tau = sample_tau(len(w0), w0.device, tau_schedule)
    eta0, eta1 = torch.randn_like(w0), torch.randn_like(w1)
    noisy0 = torch.lerp(w0.detach(), eta0, tau)
    noisy1 = torch.lerp(w1.detach(), eta1, tau)

    with torch.no_grad():
        t_flat = tau.flatten()
        real_v0, real_v1 = bi_teacher.velocity_pair(noisy0, noisy1, t_flat, a_win)
        fake_v0, fake_v1 = bi_fake.velocity_pair(noisy0, noisy1, t_flat, a_win)
        delta0 = tau * (real_v0 - fake_v0)
        delta1 = tau * (real_v1 - fake_v1)

    loss1 = 0.5 * F.mse_loss(w1.float(), (w1.float() - delta1.float()).detach())
    pos_np = np.flatnonzero(m_eff >= 1)
    if len(pos_np):
        idx_pos = torch.as_tensor(pos_np, device=w0.device)
        w0_p = w0.index_select(0, idx_pos).float()
        d0_p = delta0.index_select(0, idx_pos).float()
        loss0 = 0.5 * F.mse_loss(w0_p, (w0_p - d0_p).detach()) * (len(pos_np) / len(w0))
    else:
        loss0 = loss1.new_zeros(())
    total = 0.5 * (loss0 + loss1)
    return total, loss0.detach(), loss1.detach()


def measure_role_gradient_conflict(
    shared_or_denoise: ImageDynamics,
    ctx_source: ImageDynamics,
    bi_teacher: BidirectionalPairDynamics,
    bi_fake: BidirectionalPairDynamics,
    data,
    chains: np.ndarray,
    m_eff: np.ndarray,
    device: str | torch.device,
    nfe: int = 1,
    tau_schedule: str = "uniform",
) -> dict[str, float]:
    """Measure cosine similarity & angle (deg) between context-writing grad g_C and denoising grad g_D."""
    ctx_tmp = copy.deepcopy(ctx_source).train().requires_grad_(True)
    den_tmp = copy.deepcopy(shared_or_denoise).train().requires_grad_(True)
    ctx_tmp.zero_grad(set_to_none=True)
    den_tmp.zero_grad(set_to_none=True)

    use_amp = "cuda" in str(device)
    with torch.random.fork_rng(devices=[device] if use_amp else []):
        w0, w1, a_win = generate_sgf_window(
            "sgf_plus", ctx_tmp, den_tmp, data, chains, m_eff, device, nfe=nfe, for_training=True
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            loss, _, _ = sfdmd_student_loss(bi_teacher, bi_fake, w0, w1, a_win, m_eff, tau_schedule=tau_schedule)
        loss.backward()

    attn_c, attn_d = [], []
    ffn_c, ffn_d = [], []
    for (nc, pc), (_, pd) in zip(ctx_tmp.named_parameters(), den_tmp.named_parameters(), strict=True):
        if pc.grad is None or pd.grad is None:
            continue
        if ".qkv." in nc or ".out." in nc:
            attn_c.append(pc.grad.detach().float().flatten())
            attn_d.append(pd.grad.detach().float().flatten())
        elif ".ff." in nc:
            ffn_c.append(pc.grad.detach().float().flatten())
            ffn_d.append(pd.grad.detach().float().flatten())

    def _cos_deg(vecs_c: list[torch.Tensor], vecs_d: list[torch.Tensor]) -> tuple[float, float]:
        if not vecs_c:
            return 0.0, 90.0
        vc, vd = torch.cat(vecs_c), torch.cat(vecs_d)
        denom = (vc.norm() * vd.norm()).clamp_min(1e-20)
        cos_val = float(torch.dot(vc, vd).div(denom).clamp(-1.0, 1.0).item())
        return cos_val, float(math.degrees(math.acos(max(-1.0, min(1.0, cos_val)))))

    cos_a, deg_a = _cos_deg(attn_c, attn_d)
    cos_f, deg_f = _cos_deg(ffn_c, ffn_d)
    del ctx_tmp, den_tmp
    return dict(attn_cos=cos_a, attn_angle_deg=deg_a, ffn_cos=cos_f, ffn_angle_deg=deg_f)


@torch.no_grad()
def online_eval_h1_h4(
    ctx_eval: ImageDynamics,
    den_eval: ImageDynamics,
    causal_teacher: ImageDynamics,
    idm: IDM,
    replay: ResidentReplay,
    nfe: int,
    eval_rows: int,
    batch: int,
    seed: int,
    device: str,
) -> dict:
    rng = np.random.default_rng(seed + 125)
    out: dict[str, object] = {"split": 1}
    for h in (1, 4):
        ids = rng.permutation(replay.single[1] if h == 1 else replay.four[1])[:eval_rows]
        sums: dict[str, float] = {}

        def add(key: str, x: torch.Tensor) -> None:
            sums[key] = sums.get(key, 0.0) + x.float().sum().item()

        shuffled = np.roll(ids, 1)
        for start in range(0, len(ids), batch):
            sl = slice(start, start + batch)
            z, target, a = replay.batch(ids[sl], h, device)

            def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return (x - y).square().flatten(1).mean(1)

            add("copy_mse", mse(z, target))
            if h == 1:
                add("idm_real_mae", (idm(z, target) - a[:, 0]).abs().mean(1))
            alt = torch.as_tensor(replay.actions[replay.chains[shuffled[sl], :h]], device=device, dtype=a.dtype)
            t_fm, noisy, vt = corrupt(target)
            kv_t, _ = causal_teacher.context(z)
            add("fm_velocity_mse", mse(causal_teacher.velocity(kv_t, noisy, t_fm, a), vt))

            noises = [torch.randn_like(z) for _ in range(h)]
            for tag, control in (("correct", a), ("shuffled", alt)):
                x = z
                for j in range(h):
                    step_kv, _ = ctx_eval.context(x)
                    x = denoise_nfe(den_eval, step_kv, control[:, j], noises[j], nfe=nfe)
                add(tag + "_mse", mse(x, target))
                if h == 1:
                    add(tag + "_idm_mae_against_true_action", (idm(z, x) - a[:, 0]).abs().mean(1))
        out[f"h{h}"] = {"n": int(len(ids)), **{k: v / len(ids) for k, v in sums.items()}}
    return out


def export_sgf_checkpoint(
    *,
    mode: str,
    nfe: int,
    step: int,
    teacher_step: int,
    ema_student: ImageDynamics,
    ema_ctx: ImageDynamics | None,
    teacher_path: Path,
    destination: Path,
) -> None:
    with teacher_path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    payload = dict(
        student=ema_student.state_dict(),
        context=ema_ctx.state_dict() if ema_ctx is not None else None,
        mode=mode,
        nfe=nfe,
        t_max=TEACHER_T_MAX,
        step=step,
        teacher_step=teacher_step,
        inference_teacher_sha256=fingerprint,
        method=f"{mode}_nfe{nfe}",
    )
    pending = destination.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(destination)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--nfe", type=int, choices=(1, 2), default=1)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--causal-teacher", type=Path, required=True)
    p.add_argument("--bi-teacher", type=Path, required=True)
    p.add_argument("--student-init", type=Path, required=True)
    p.add_argument("--aux", type=Path, default=AUX)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--k-max", type=int, default=31)
    p.add_argument("--student-lr", type=float, default=6e-6)
    p.add_argument("--ctx-lr", type=float, default=None)
    p.add_argument("--fake-lr", type=float, default=1e-5)
    p.add_argument("--fake-ratio", type=int, default=5)
    p.add_argument("--critic-warmup", type=int, default=50)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--tau-schedule", choices=("shift3", "uniform"), default="uniform")
    p.add_argument("--conflict-every", type=int, default=250)
    p.add_argument("--milestones", type=int, nargs="+", default=[250, 500, 750, 1000])
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-rows", type=int, default=256)
    p.add_argument("--seed", type=int, default=4271)
    p.add_argument("--resident", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device(device))

    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        if (args.out / "latest.pt").exists() and args.resume is None:
            raise FileExistsError(f"Output directory {args.out} already contains latest.pt")

        data = ResidentReplay(args.data, device, args.resident)
        pred_table = build_predecessor_table(data)

        aux_ck = load(args.aux)
        idm = frozen(IDM()).to(device)
        cov = frozen(Coverage()).to(device)
        idm.load_state_dict(aux_ck["idm"])
        cov.load_state_dict(aux_ck["coverage"])
        del aux_ck

        causal_teacher = ImageDynamics()
        ct_ck = load(args.causal_teacher)
        causal_teacher.load_state_dict(ct_ck["model"])
        teacher_step = ct_ck["step"]
        del ct_ck
        causal_teacher = frozen(causal_teacher).to(device)

        bi_teacher = BidirectionalPairDynamics()
        bi_ck = load(args.bi_teacher)
        bi_teacher.load_state_dict(bi_ck["bi_teacher"] if "bi_teacher" in bi_ck else bi_ck["model"])
        del bi_ck
        bi_teacher = frozen(bi_teacher).to(device)

        student_raw = ImageDynamics().to(device)
        init_ck = load(args.student_init)
        student_raw.load_state_dict(init_ck["student"] if "student" in init_ck else init_ck["model"])
        del init_ck
        student_raw.train().requires_grad_(True)
        ema_student = copy.deepcopy(student_raw).eval().requires_grad_(False)

        ctx_lr = args.student_lr if args.ctx_lr is None else args.ctx_lr
        if args.mode == "sf_frozen_ctx":
            ctx_raw = causal_teacher
            ema_ctx = None
        elif args.mode in ("sf_shared_detach", "sgf_shared_grad"):
            ctx_raw = student_raw
            ema_ctx = ema_student
        elif args.mode == "sgf_plus":
            ctx_raw = copy.deepcopy(causal_teacher).train().requires_grad_(True)
            ema_ctx = copy.deepcopy(ctx_raw).eval().requires_grad_(False)
        else:
            raise ValueError(f"Unexpected mode: {args.mode}")

        fake_raw = copy.deepcopy(bi_teacher).train().requires_grad_(True)

        student_params = list(student_raw.parameters())
        ema_student_params = list(ema_student.parameters())
        ctx_params = list(ctx_raw.parameters()) if args.mode == "sgf_plus" else []
        ema_ctx_params = list(ema_ctx.parameters()) if args.mode == "sgf_plus" else []

        opt_groups = [{"params": student_params, "lr": args.student_lr}]
        if args.mode == "sgf_plus":
            opt_groups.append({"params": ctx_params, "lr": ctx_lr})
        all_gen_params = student_params + ctx_params

        student_opt = torch.optim.AdamW(opt_groups, betas=(0.0, 0.999), weight_decay=0.0, fused=True)
        fake_params = list(fake_raw.parameters())
        fake_opt = torch.optim.AdamW(fake_params, lr=args.fake_lr, betas=(0.0, 0.999), weight_decay=0.0, fused=True)

        def sync_grads(params: list[torch.nn.Parameter]) -> None:
            if world <= 1:
                return
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world)
            for p, synced in zip(params, torch._utils._unflatten_dense_tensors(flat, grads)):
                if p.grad is None:
                    p.grad = synced
                else:
                    p.grad.copy_(synced)

        rows = data.single[0]
        global_batch = args.batch * world
        spe = math.ceil(len(rows) / global_batch)
        stop = args.steps
        milestones = set(args.milestones) | {stop}
        step = 0
        best_h4_mse = float("inf")

        rng = np.random.default_rng([args.seed, rank, 3])
        fake_rng = np.random.default_rng([args.seed, rank, 9917])
        torch.cuda.manual_seed(args.seed + 4999 * (rank + 1))

        if args.resume is not None:
            ck = load(args.resume)
            student_raw.load_state_dict(ck["online_student"])
            ema_student.load_state_dict(ck["student"])
            if args.mode == "sgf_plus":
                ctx_raw.load_state_dict(ck["online_context"])
                ema_ctx.load_state_dict(ck["context"])
            fake_raw.load_state_dict(ck["fake"])
            student_opt.load_state_dict(ck["student_optimizer"])
            fake_opt.load_state_dict(ck["fake_optimizer"])
            step = ck["step"]
            best_h4_mse = ck.get("best_h4_mse", float("inf"))
            st = ck["rank_rng"][rank]
            rng.bit_generator.state = st["numpy"]
            fake_rng.bit_generator.state = st["fake_numpy"]
            torch.cuda.set_rng_state(st["cuda"], device)
            del ck

        cfg_dict = {k: (str(v.resolve()) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        cfg_dict.update(world=world, global_batch=global_batch, steps_per_epoch=spe, teacher_step=teacher_step)

        n_depths = args.k_max + 1

        def sample_depths(np_rng: np.random.Generator, bsz: int) -> np.ndarray:
            base = (np.arange(bsz) + int(np_rng.integers(0, n_depths))) % n_depths
            return np_rng.permutation(base).astype(np.int64)

        if rank == 0:
            (args.out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
            if step == 0:
                eval_ctx_net = causal_teacher if ema_ctx is None else ema_ctx
                with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                    torch.cuda.manual_seed(args.seed + 95)
                    val0 = online_eval_h1_h4(
                        eval_ctx_net, ema_student, causal_teacher, idm, data, args.nfe, args.eval_rows, args.batch, args.seed, device
                    )
                with (args.out / "metrics.jsonl").open("a") as fp:
                    fp.write(json.dumps(dict(stage=args.mode, step=0, **val0), allow_nan=False) + "\n")
        if world > 1:
            dist.barrier()

        def run_critic_steps(num_steps: int) -> torch.Tensor:
            student_raw.requires_grad_(False)
            if args.mode == "sgf_plus":
                ctx_raw.requires_grad_(False)
            fake_raw.requires_grad_(True)
            acc = torch.zeros((), device=device)

            chunk = args.fake_ratio
            done = 0
            while done < num_steps:
                cur_n = min(chunk, num_steps - done)
                all_ids = np.concatenate([fake_rng.choice(rows, size=args.batch, replace=False) for _ in range(cur_n)])
                all_depths = np.concatenate([sample_depths(fake_rng, args.batch) for _ in range(cur_n)])
                chains_all, m_eff_all = sample_rollout_chains(all_ids, all_depths, pred_table)
                with torch.no_grad():
                    w0_all, w1_all, a_all = generate_sgf_window(
                        args.mode, ctx_raw, student_raw, data, chains_all, m_eff_all, device, nfe=args.nfe, for_training=False
                    )
                for sub_i in range(cur_n):
                    sl = slice(sub_i * args.batch, (sub_i + 1) * args.batch)
                    fake_opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        floss = fake_bi_loss(fake_raw, w0_all[sl], w1_all[sl], a_all[sl], tau_schedule=args.tau_schedule)
                    floss.backward()
                    sync_grads(fake_params)
                    torch.nn.utils.clip_grad_norm_(fake_params, 1.0, error_if_nonfinite=True)
                    fake_opt.step()
                    acc += floss.detach().float() / num_steps
                del w0_all, w1_all, a_all
                done += cur_n

            fake_opt.zero_grad(set_to_none=True)
            if world > 1:
                dist.all_reduce(acc, op=dist.ReduceOp.SUM)
                acc.div_(world)
            return acc

        if step == 0 and args.critic_warmup > 0:
            warm_loss = run_critic_steps(args.critic_warmup)
            if rank == 0:
                row0: dict[str, object] = dict(step=0, critic_warmup=args.critic_warmup, fake_score_loss=float(warm_loss.item()))
                if args.conflict_every > 0:
                    c_ids = rng.choice(rows, size=min(args.batch, 32), replace=False)
                    c_ch, c_me = sample_rollout_chains(c_ids, sample_depths(rng, len(c_ids)), pred_table)
                    row0["role_gradient_conflict"] = measure_role_gradient_conflict(
                        student_raw, ctx_raw, bi_teacher, fake_raw, data, c_ch, c_me, device, args.nfe, args.tau_schedule
                    )
                with (args.out / "train.jsonl").open("a") as fp:
                    fp.write(json.dumps(row0, allow_nan=False) + "\n")

        resumed = step
        began = time.monotonic()
        while step < stop:
            epoch, slot = divmod(step, spe)
            if slot == 0 or step == resumed:
                order = np.random.default_rng(args.seed + epoch).permutation(rows)
            full = order[slot * len(rows) // spe : (slot + 1) * len(rows) // spe]
            ids = full[rank::world]

            fake_loss_val = run_critic_steps(args.fake_ratio)

            student_raw.requires_grad_(True)
            if args.mode == "sgf_plus":
                ctx_raw.requires_grad_(True)
            fake_raw.requires_grad_(False)
            student_opt.zero_grad(set_to_none=True)

            chains, m_eff = sample_rollout_chains(ids, sample_depths(rng, len(ids)), pred_table)
            w0, w1, a_win = generate_sgf_window(
                args.mode, ctx_raw, student_raw, data, chains, m_eff, device, nfe=args.nfe, for_training=True
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                s_loss, l0_part, l1_part = sfdmd_student_loss(
                    bi_teacher, fake_raw, w0, w1, a_win, m_eff, tau_schedule=args.tau_schedule
                )

            s_loss.backward()
            if step == 1:
                if student_raw.layers[0].qkv.weight.grad is None:
                    raise RuntimeError("Autograd integrity failure: denoiser qkv.weight.grad is None")
                if args.mode == "sgf_plus" and ctx_raw.layers[0].qkv.weight.grad is None:
                    raise RuntimeError("Autograd integrity failure: context writer qkv.weight.grad is None")

            sync_grads(all_gen_params)
            norm = torch.nn.utils.clip_grad_norm_(all_gen_params, 1.0, error_if_nonfinite=True)
            student_opt.step()
            student_opt.zero_grad(set_to_none=True)
            step += 1

            with torch.no_grad():
                torch._foreach_lerp_(ema_student_params, student_params, 1.0 - args.ema_decay)
                if args.mode == "sgf_plus":
                    torch._foreach_lerp_(ema_ctx_params, ctx_params, 1.0 - args.ema_decay)

            if step == 1 or step % args.log_every == 0 or step == stop:
                stats = torch.stack([s_loss.detach().float(), l0_part.float(), l1_part.float(), torch.tensor(float(m_eff.mean()), device=device)])
                if world > 1:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                    stats.div_(world)
                conflict_info = None
                if rank == 0 and args.conflict_every > 0 and (step % args.conflict_every == 0 or step == stop):
                    conflict_info = measure_role_gradient_conflict(
                        student_raw, ctx_raw, bi_teacher, fake_raw, data, chains[:32], m_eff[:32], device, args.nfe, args.tau_schedule
                    )
                if rank == 0:
                    elapsed = time.monotonic() - began
                    row = dict(
                        step=step,
                        mode=args.mode,
                        nfe=args.nfe,
                        epoch=step / spe,
                        dmd_loss=float(stats[0].item()),
                        w0_dmd_loss=float(stats[1].item()),
                        w1_dmd_loss=float(stats[2].item()),
                        fake_score_loss=float(fake_loss_val.item()),
                        mean_rollout_depth=float(stats[3].item()),
                        grad_norm=float(norm.item()),
                        lr=args.student_lr,
                        ctx_lr=ctx_lr if args.mode == "sgf_plus" else 0.0,
                        elapsed=elapsed,
                        s_per_update=elapsed / (step - resumed),
                    )
                    if conflict_info is not None:
                        row["role_gradient_conflict"] = conflict_info
                    with (args.out / "train.jsonl").open("a") as fp:
                        fp.write(json.dumps(row, allow_nan=False) + "\n")

            if step in milestones:
                lrng = dict(numpy=rng.bit_generator.state, fake_numpy=fake_rng.bit_generator.state, cuda=torch.cuda.get_rng_state(device))
                allrng = [None for _ in range(world)]
                if world > 1:
                    dist.all_gather_object(allrng, lrng)
                else:
                    allrng = [lrng]

                if rank == 0:
                    eval_ctx_net = causal_teacher if ema_ctx is None else ema_ctx
                    with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                        torch.cuda.manual_seed(args.seed + 95)
                        val = online_eval_h1_h4(
                            eval_ctx_net, ema_student, causal_teacher, idm, data, args.nfe, args.eval_rows, args.batch, args.seed, device
                        )
                    with (args.out / "metrics.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(stage=args.mode, step=step, **val), allow_nan=False) + "\n")

                    ema_sd = ema_student.state_dict()
                    ctx_sd = ema_ctx.state_dict() if ema_ctx is not None else None
                    state = dict(
                        student=ema_sd,
                        model=ema_sd,
                        context=ctx_sd,
                        mode=args.mode,
                        nfe=args.nfe,
                        t_max=TEACHER_T_MAX,
                        online_student=student_raw.state_dict(),
                        online_context=ctx_raw.state_dict() if args.mode == "sgf_plus" else None,
                        fake=fake_raw.state_dict(),
                        step=step,
                        best_h4_mse=best_h4_mse,
                        student_optimizer=student_opt.state_dict(),
                        fake_optimizer=fake_opt.state_dict(),
                        rank_rng=allrng,
                        config=cfg_dict,
                        teacher_step=teacher_step,
                    )
                    tmp = args.out / "latest.tmp"
                    torch.save(state, tmp)
                    tmp.replace(args.out / "latest.pt")
                    export_sgf_checkpoint(
                        mode=args.mode,
                        nfe=args.nfe,
                        step=step,
                        teacher_step=teacher_step,
                        ema_student=ema_student,
                        ema_ctx=ema_ctx,
                        teacher_path=args.causal_teacher,
                        destination=args.out / f"student_s{step:04d}.pt",
                    )
                    h4_mse = float(val["h4"]["correct_mse"])
                    if h4_mse <= best_h4_mse:
                        best_h4_mse = h4_mse
                        export_sgf_checkpoint(
                            mode=args.mode,
                            nfe=args.nfe,
                            step=step,
                            teacher_step=teacher_step,
                            ema_student=ema_student,
                            ema_ctx=ema_ctx,
                            teacher_path=args.causal_teacher,
                            destination=args.out / "student.pt",
                        )
                if world > 1:
                    dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
