"""Two-frame bidirectional Flow-Matching teacher p_bi(z_t, z_{t+1} | a_t)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .distributed import ResidentReplay
from .model import IDM, rotate, rotation
from .paths import AUX, DATA
from .train import frozen, load


class BiLayer(nn.Module):
    """DiT block with per-frame AdaLN modulation and unmasked 2-frame (392x392) 3D-RoPE attention."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.q_norm = nn.RMSNorm(d, eps=1e-5)
        self.k_norm = nn.RMSNorm(d, eps=1e-5)
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.mod = nn.Parameter(torch.randn(1, 1, 6, d) / d**0.5)

    def forward(self, x: torch.Tensor, emb_pair: torch.Tensor, rot01: torch.Tensor) -> torch.Tensor:
        b, two, n_tok, d = x.shape
        shift, scale, gate, s2, c2, g2 = (emb_pair + self.mod).to(x.dtype).unbind(2)
        h = self.ln1(x) * (1.0 + scale[:, :, None, :]) + shift[:, :, None, :]
        q, k, v = self.qkv(h.reshape(b, two * n_tok, d)).chunk(3, dim=-1)

        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = rotate(to_heads(self.q_norm(q).to(v.dtype)), rot01)
        k = rotate(to_heads(self.k_norm(k).to(v.dtype)), rot01)
        v = to_heads(v)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, two, n_tok, d)
        x = x + gate[:, :, None, :] * self.out(y)
        h2 = self.ln2(x) * (1.0 + c2[:, :, None, :]) + s2[:, :, None, :]
        return x + g2[:, :, None, :] * self.ff(h2)


class BidirectionalPairDynamics(nn.Module):
    """Joint 2-frame Flow-Matching velocity network v_phi(x0_tau, x1_tau, tau, a_t) -> (v0, v1)."""

    def __init__(self, d: int = 512, depth: int = 12, heads: int = 8):
        super().__init__()
        self.d = d
        self.patch = nn.Conv3d(16, d, (1, 2, 2), stride=(1, 2, 2))
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.layers = nn.ModuleList(BiLayer(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.bias = nn.Parameter(torch.randn(1, 1, 2, d) / d**0.5)
        self.head = nn.Linear(d, 64)
        self.controls = nn.Sequential(nn.Linear(12, d), nn.SiLU(), nn.Linear(d, d))
        self.pre_controls = nn.Sequential(nn.Linear(12, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.pre_controls[-1].weight)
        nn.init.zeros_(self.pre_controls[-1].bias)

        rot0 = rotation(d // heads, 0)
        rot1 = rotation(d // heads, 1)
        self.register_buffer("rot01", torch.cat((rot0, rot1), dim=2), persistent=False)
        self.register_buffer("freq", 10000 ** (-torch.arange(128, dtype=torch.float64) / 128), persistent=False)

    def load_from_causal_fm(self, state_dict: dict[str, torch.Tensor]) -> dict[str, list[str]]:
        """Warm-start shared DiT trunk and frame-1 action projection from causal ImageDynamics."""
        inc = self.load_state_dict(state_dict, strict=False)
        expected_missing = {k for k in self.state_dict() if k.startswith("pre_controls.")}
        if inc.unexpected_keys or set(inc.missing_keys) != expected_missing:
            raise ValueError(f"Unexpected causal->bidirectional key mismatch: {inc}")
        return dict(matched=sorted(state_dict.keys()), fresh=sorted(inc.missing_keys))

    def _tokens(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1:] != (16, 28, 28):
            raise ValueError(f"Expected [B, 16, 28, 28], got {z.shape}")
        return self.patch(z.unsqueeze(2)).flatten(2).transpose(1, 2)

    def _time(self, t: torch.Tensor) -> torch.Tensor:
        phase = 1000.0 * t.reshape(-1, 1).double() * self.freq
        return self.time(torch.cat((phase.cos(), phase.sin()), dim=1).float())

    def velocity_pair(
        self,
        noisy0: torch.Tensor,
        noisy1: torch.Tensor,
        t: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = len(noisy0)
        if noisy1.shape != noisy0.shape:
            raise ValueError(f"Frame pair shape mismatch: {noisy0.shape} vs {noisy1.shape}")
        if actions.ndim == 2:
            actions = actions[:, None]
        if actions.shape != (b, 1, 2) or t.numel() != b:
            raise ValueError(f"Expected single action [B,1,2] and scalar t [B], got {actions.shape}, {t.shape}")

        ctrl12 = F.pad(F.pad(actions, (0, 1), value=1.0), (0, 0, 0, 3)).flatten(1)
        t_emb = self._time(t)
        e0 = t_emb + self.pre_controls(ctrl12)
        e1 = t_emb + self.controls(ctrl12)
        e_pair = torch.stack((e0, e1), dim=1)
        emb_pair = self.condition(e_pair).reshape(b, 2, 6, self.d)

        x = torch.stack((self._tokens(noisy0), self._tokens(noisy1)), dim=1)
        for layer in self.layers:
            x = layer(x, emb_pair, self.rot01)

        shift, scale = (self.bias + e_pair[:, :, None, :]).to(x.dtype).unbind(2)
        y = self.head(self.norm(x) * (1.0 + scale[:, :, None, :]) + shift[:, :, None, :])
        y = y.reshape(b, 2, 14, 14, 2, 2, 16).permute(0, 1, 6, 2, 4, 3, 5).reshape(b, 2, 16, 28, 28).float()
        return y[:, 0], y[:, 1]

    @torch.no_grad()
    def sample_pair(
        self,
        actions: torch.Tensor,
        noise0: torch.Tensor,
        noise1: torch.Tensor,
        nfe: int = 8,
        t_min: float = 0.02,
        t_max: float = 0.98,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x0, x1 = noise0.clone(), noise1.clone()
        dt = 1.0 / nfe
        for j in range(nfe):
            s = max(t_min, min(t_max, 1.0 - j / nfe))
            t_vec = x0.new_full((len(x0),), s)
            v0, v1 = self.velocity_pair(x0, x1, t_vec, actions)
            x0 = x0 - v0 * dt
            x1 = x1 - v1 * dt
        return x0, x1


def corrupt_pair(
    z0: torch.Tensor, z1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = torch.rand(len(z0), device=z0.device) * 0.96 + 0.02
    t4 = t[:, None, None, None]
    eps0 = torch.randn_like(z0)
    eps1 = torch.randn_like(z1)
    return t, torch.lerp(z0, eps0, t4), torch.lerp(z1, eps1, t4), eps0 - z0, eps1 - z1


@torch.no_grad()
def evaluate_bi_teacher(
    model: BidirectionalPairDynamics,
    idm: IDM,
    data: ResidentReplay,
    eval_rows: int,
    batch_size: int,
    nfe: int,
    seed: int,
    device: str,
) -> dict[str, float]:
    rng = np.random.default_rng(seed + 125)
    ids = rng.permutation(data.single[1])[:eval_rows]
    shuffled_ids = np.roll(ids, 1)
    sums: dict[str, float] = {}

    def add(k: str, v: torch.Tensor) -> None:
        sums[k] = sums.get(k, 0.0) + float(v.float().sum().item())

    for start in range(0, len(ids), batch_size):
        sl = slice(start, start + batch_size)
        z0, z1, a = data.batch(ids[sl], 1, device)
        _, _, a_alt = data.batch(shuffled_ids[sl], 1, device)

        t, n0, n1, want0, want1 = corrupt_pair(z0, z1)
        v0, v1 = model.velocity_pair(n0, n1, t, a)
        m0 = (v0 - want0).square().flatten(1).mean(1)
        m1 = (v1 - want1).square().flatten(1).mean(1)
        add("fm_v0_mse", m0)
        add("fm_v1_mse", m1)
        add("fm_pair_mse", 0.5 * (m0 + m1))

        g0, g1 = model.sample_pair(a, torch.randn_like(z0), torch.randn_like(z1), nfe=nfe)
        add("gen_idm_mae_correct", (idm(g0, g1) - a[:, 0]).abs().mean(1))
        add("gen_idm_mae_shuffled", (idm(g0, g1) - a_alt[:, 0]).abs().mean(1))
        add("real_idm_mae", (idm(z0, z1) - a[:, 0]).abs().mean(1))

    return {"n": len(ids), **{k: v / len(ids) for k, v in sums.items()}}


class _PairObjective(nn.Module):
    def __init__(self, model: BidirectionalPairDynamics):
        super().__init__()
        self.model = model

    def forward(self, noisy0: torch.Tensor, noisy1: torch.Tensor, t: torch.Tensor, actions: torch.Tensor):
        return self.model.velocity_pair(noisy0, noisy1, t, actions)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--init-fm", type=Path, required=True, help="Causal selected_fm.pt checkpoint for warm-start")
    p.add_argument("--aux", type=Path, default=AUX)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-rows", type=int, default=512)
    p.add_argument("--nfe", type=int, default=8)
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
        aux_ck = load(args.aux)
        idm = IDM().to(device)
        idm.load_state_dict(aux_ck["idm"])
        frozen(idm)
        del aux_ck

        raw_model = BidirectionalPairDynamics().to(device)
        fm_ck = load(args.init_fm)
        init_record = raw_model.load_from_causal_fm(fm_ck["model"])
        source_fm_step = fm_ck.get("step", None)
        del fm_ck

        ema_model = copy.deepcopy(raw_model).eval().requires_grad_(False)
        wrapper = _PairObjective(raw_model).to(device)
        runner = (
            DistributedDataParallel(wrapper, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
            if world > 1
            else wrapper
        )
        raw_params = list(raw_model.parameters())
        ema_params = list(ema_model.parameters())
        opt = torch.optim.AdamW(raw_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, fused=True)

        rows = data.single[0]
        global_batch = args.batch * world
        spe = math.ceil(len(rows) / global_batch)
        stop = args.steps
        step = 0
        best_val_mse = float("inf")

        rng = np.random.default_rng([args.seed, rank, 1])
        torch.cuda.manual_seed(args.seed + 2719 * (rank + 1))

        if args.resume is not None:
            ck = load(args.resume)
            raw_model.load_state_dict(ck["online_model"])
            ema_model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            best_val_mse = ck.get("best_val_mse", float("inf"))
            st = ck["rank_rng"][rank]
            rng.bit_generator.state = st["numpy"]
            torch.cuda.set_rng_state(st["cuda"], device)
            del ck

        cfg_dict = {k: (str(v.resolve()) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        cfg_dict.update(world=world, global_batch=global_batch, steps_per_epoch=spe, source_fm_step=source_fm_step)
        if rank == 0:
            (args.out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
            if step == 0:
                with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                    torch.cuda.manual_seed(args.seed + 95)
                    val0 = evaluate_bi_teacher(ema_model, idm, data, args.eval_rows, args.batch, args.nfe, args.seed, device)
                with (args.out / "metrics.jsonl").open("a") as fp:
                    fp.write(json.dumps(dict(stage="bi_teacher", step=0, **val0), allow_nan=False) + "\n")
        if world > 1:
            dist.barrier()

        resumed = step
        began = time.monotonic()
        while step < stop:
            epoch, slot = divmod(step, spe)
            if slot == 0 or step == resumed:
                order = np.random.default_rng(args.seed + epoch).permutation(rows)
            full = order[slot * len(rows) // spe : (slot + 1) * len(rows) // spe]
            ids = full[rank::world]
            z0, z1, a = data.batch(ids, 1, device)

            if step + 1 <= args.warmup:
                lr = args.lr * (step + 1) / max(args.warmup, 1)
            else:
                prog = (step + 1 - args.warmup) / max(1, stop - args.warmup)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g in opt.param_groups:
                g["lr"] = lr

            with torch.autocast("cuda", dtype=torch.bfloat16):
                t, n0, n1, want0, want1 = corrupt_pair(z0, z1)
                v0, v1 = runner(n0, n1, t, a)
                loss0 = F.mse_loss(v0, want0)
                loss1 = F.mse_loss(v1, want1)
                loss = 0.5 * (loss0 + loss1) * (len(ids) * world / len(full))

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(raw_params, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            ema_d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, raw_params, 1.0 - ema_d)

            if step == 1 or step % args.log_every == 0 or step == stop:
                stats = torch.stack([loss.detach().float(), loss0.detach().float(), loss1.detach().float()])
                if world > 1:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                stats = stats / world
                if rank == 0:
                    elapsed = time.monotonic() - began
                    row = dict(
                        step=step,
                        epoch=step / spe,
                        loss=float(stats[0].item()),
                        v0_loss=float(stats[1].item()),
                        v1_loss=float(stats[2].item()),
                        grad_norm=float(norm.item()),
                        lr=lr,
                        elapsed=elapsed,
                        s_per_update=elapsed / (step - resumed),
                    )
                    with (args.out / "train.jsonl").open("a") as fp:
                        fp.write(json.dumps(row, allow_nan=False) + "\n")

            if step % args.save_every == 0 or step == stop:
                lrng = dict(numpy=rng.bit_generator.state, cuda=torch.cuda.get_rng_state(device))
                allrng = [None for _ in range(world)]
                if world > 1:
                    dist.all_gather_object(allrng, lrng)
                else:
                    allrng = [lrng]

                if rank == 0:
                    with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                        torch.cuda.manual_seed(args.seed + 95)
                        val = evaluate_bi_teacher(ema_model, idm, data, args.eval_rows, args.batch, args.nfe, args.seed, device)
                    with (args.out / "metrics.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(stage="bi_teacher", step=step, **val), allow_nan=False) + "\n")

                    is_best = val["fm_pair_mse"] <= best_val_mse
                    if is_best:
                        best_val_mse = val["fm_pair_mse"]
                    ema_sd = ema_model.state_dict()
                    state = dict(
                        model=ema_sd,
                        bi_teacher=ema_sd,
                        online_model=raw_model.state_dict(),
                        step=step,
                        best_val_mse=best_val_mse,
                        optimizer=opt.state_dict(),
                        rank_rng=allrng,
                        config=cfg_dict,
                        init_record=init_record,
                        source_fm_step=source_fm_step,
                    )
                    tmp = args.out / "latest.tmp"
                    torch.save(state, tmp)
                    tmp.replace(args.out / "latest.pt")
                    if is_best:
                        best_tmp = args.out / "bi_teacher.tmp"
                        torch.save(dict(model=ema_sd, step=step, val_metrics=val, source_fm_step=source_fm_step), best_tmp)
                        best_tmp.replace(args.out / "bi_teacher.pt")
                if world > 1:
                    dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
