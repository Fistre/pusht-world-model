"""Clean-Frame Encoder-Anchored SGF+ Distillation (`kv_norm`, `gt_fm`, and `func_fm` anchors).

Trains decoupled `(ctx_raw, student_raw)` under SGF+ (Pass-2 differentiable KV on self-generated rollouts)
while anchoring `ctx_raw` on clean dataset frames `(z_0, z_1, a_0)` via gradient-balanced objectives:
  1. `kv_norm`: Per-layer variance-normalized MSE against frozen `causal_teacher.context(z_0)` (matched bf16).
  2. `gt_fm`: Ground-truth Flow-Matching MSE `||teacher.velocity(ctx(z_0), x_t, t, a_0) - (eps - z_1)||^2`
     through the frozen teacher denoiser (`causal_teacher.velocity`).
  3. `func_fm`: Variance-reduced functional FM MSE `||teacher.velocity(ctx(z_0), ...) - teacher.velocity(teacher.context(z_0), ...)||^2`
     through the frozen teacher denoiser (exact 0 loss/noise at initialization).

Gradient balancing on `theta_c` (`ctx_raw`):
  - `s_loss` (`SGF+` 2-frame Bi-DMD) computes `g_d` on `student_raw` and `g_sgf` on `ctx_raw`.
  - `anc_loss` computes `g_anc = autograd.grad(anc_loss, ctx_params)` ONLY on `ctx_raw` (never touching `student_raw`).
  - Combines `g_ctx = g_sgf + alpha_eff * g_anc`, where
        `alpha_eff = min(anchor_lambda, anchor_max_ratio * ||g_sgf||_2 / max(||g_anc||_2, 1e-12))`
    so clean-frame drift triggers a smooth restoring spring while guaranteeing `||alpha_eff * g_anc||_2 <= rho * ||g_sgf||_2`
    (preventing the 185x-500x raw anchor gradient norm from drowning out SGF+ adaptation on blurred rollouts).
"""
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
import torch.distributed as dist
from torch.nn import functional as F

from .bi_model import BidirectionalPairDynamics
from .sfdmd import (
    build_predecessor_table,
    export_sgf_checkpoint,
    fake_bi_loss,
    generate_sgf_window,
    measure_role_gradient_conflict,
    online_eval_h1_h4,
    sample_rollout_chains,
    sfdmd_student_loss,
)
from .distill import TEACHER_T_MAX
from .distributed import ResidentReplay
from .model import Coverage, IDM, ImageDynamics
from .train import corrupt, frozen, load


ANCHOR_MODES = ("none", "kv_norm", "gt_fm", "func_fm")


def compute_clean_encoder_anchor_loss(
    anchor_mode: str,
    ctx_net: ImageDynamics,
    frozen_teacher: ImageDynamics,
    z0_clean: torch.Tensor,
    z1_clean: torch.Tensor,
    a0_clean: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    """Compute clean-frame encoder anchor loss with matched `bfloat16` (`cache_enabled=False`) precision."""
    use_amp = "cuda" in str(device)
    if anchor_mode == "kv_norm":
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            kv_ref, _ = frozen_teacher.context(z0_clean)
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            kv_on, _ = ctx_net.context(z0_clean)
        tot = torch.zeros((), device=z0_clean.device, dtype=torch.float32)
        for (ko, vo), (kr, vr) in zip(kv_on, kv_ref, strict=True):
            kr_f = kr.detach().float()
            vr_f = vr.detach().float()
            k_var = kr_f.square().mean().clamp_min(1e-6)
            v_var = vr_f.square().mean().clamp_min(1e-6)
            tot = tot + 0.5 * (
                F.mse_loss(ko.float(), kr_f) / k_var + F.mse_loss(vo.float(), vr_f) / v_var
            )
        return tot / len(kv_ref)

    if anchor_mode == "gt_fm":
        t_fm, x_noisy, v_gt = corrupt(z1_clean)
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            kv_on, _ = ctx_net.context(z0_clean)
            v_pred = frozen_teacher.velocity(kv_on, x_noisy, t_fm, a0_clean)
        return F.mse_loss(v_pred.float(), v_gt.detach().float())

    if anchor_mode == "func_fm":
        t_fm, x_noisy, _ = corrupt(z1_clean)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            kv_ref, _ = frozen_teacher.context(z0_clean)
            v_ref = frozen_teacher.velocity(kv_ref, x_noisy, t_fm, a0_clean).detach().float()
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            kv_on, _ = ctx_net.context(z0_clean)
            v_pred = frozen_teacher.velocity(kv_on, x_noisy, t_fm, a0_clean)
        return F.mse_loss(v_pred.float(), v_ref)

    raise ValueError(f"Unsupported anchor_mode={anchor_mode}")


def apply_balanced_encoder_anchor(
    *,
    anchor_mode: str,
    anchor_lambda: float,
    anchor_max_ratio: float,
    ctx_net: ImageDynamics,
    ctx_params: list[torch.nn.Parameter],
    frozen_teacher: ImageDynamics,
    z0_clean: torch.Tensor,
    z1_clean: torch.Tensor,
    a0_clean: torch.Tensor,
    device: str | torch.device,
    sync_grad_list_fn=None,
) -> dict[str, float]:
    """Compute `g_anc` on `ctx_params` via `autograd.grad` and add `alpha_eff * g_anc` in-place to `ctx_params` grads."""
    sgf_flat = torch.cat(
        [
            p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p).float().flatten()
            for p in ctx_params
        ]
    )
    sgf_gnorm = float(sgf_flat.norm().item())

    if anchor_mode == "none" or anchor_lambda <= 0.0 or anchor_max_ratio <= 0.0:
        return dict(
            anchor_loss=0.0,
            sgf_ctx_gnorm=sgf_gnorm,
            raw_anc_gnorm=0.0,
            eff_anc_gnorm=0.0,
            alpha_eff=0.0,
            cos_sgf_anc=0.0,
        )

    anc_loss = compute_clean_encoder_anchor_loss(
        anchor_mode, ctx_net, frozen_teacher, z0_clean, z1_clean, a0_clean, device
    )
    raw_grads = torch.autograd.grad(anc_loss, ctx_params, retain_graph=False, allow_unused=True)
    anc_list = [g.detach() if g is not None else torch.zeros_like(p) for p, g in zip(ctx_params, raw_grads, strict=True)]
    if sync_grad_list_fn is not None:
        anc_list = sync_grad_list_fn(anc_list)

    anc_flat = torch.cat([g.float().flatten() for g in anc_list])
    raw_anc_gnorm = float(anc_flat.norm().item())

    if raw_anc_gnorm <= 1e-12:
        alpha_eff = float(anchor_lambda)
        eff_anc_gnorm = 0.0
        cos_val = 0.0
    else:
        cap_alpha = (anchor_max_ratio * sgf_gnorm) / raw_anc_gnorm
        alpha_eff = float(min(anchor_lambda, cap_alpha))
        eff_anc_gnorm = alpha_eff * raw_anc_gnorm
        denom = sgf_gnorm * raw_anc_gnorm
        cos_val = float(torch.dot(sgf_flat, anc_flat).item() / denom) if denom > 1e-16 else 0.0
        with torch.no_grad():
            for p, g_a in zip(ctx_params, anc_list, strict=True):
                if p.grad is None:
                    p.grad = g_a.to(p.dtype).mul(alpha_eff)
                else:
                    p.grad.add_(g_a.to(p.grad.dtype), alpha=alpha_eff)

    return dict(
        anchor_loss=float(anc_loss.detach().item()),
        sgf_ctx_gnorm=sgf_gnorm,
        raw_anc_gnorm=raw_anc_gnorm,
        eff_anc_gnorm=eff_anc_gnorm,
        alpha_eff=alpha_eff,
        cos_sgf_anc=cos_val,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor-mode", choices=ANCHOR_MODES, required=True)
    p.add_argument("--anchor-lambda", type=float, default=0.02, help="Base spring weight before max-ratio cap")
    p.add_argument("--anchor-max-ratio", type=float, default=0.5, help="Max ||alpha * g_anc||_2 / ||g_sgf||_2 on ctx")
    p.add_argument("--anchor-batch", type=int, default=64, help="Per-GPU clean transitions for encoder anchor")
    p.add_argument("--nfe", type=int, choices=(1, 2), default=1)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--causal-teacher", type=Path, required=True)
    p.add_argument("--bi-teacher", type=Path, required=True)
    p.add_argument("--student-init", type=Path, required=True)
    p.add_argument("--aux", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64, help="Per-GPU batch size (1 GPU x 64 = 64 global)")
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

        ctx_raw = copy.deepcopy(causal_teacher).train().requires_grad_(True)
        ema_ctx = copy.deepcopy(ctx_raw).eval().requires_grad_(False)
        fake_raw = copy.deepcopy(bi_teacher).train().requires_grad_(True)

        ctx_lr = args.student_lr if args.ctx_lr is None else args.ctx_lr
        student_params = list(student_raw.parameters())
        ema_student_params = list(ema_student.parameters())
        ctx_params = list(ctx_raw.parameters())
        ema_ctx_params = list(ema_ctx.parameters())
        all_gen_params = student_params + ctx_params

        student_opt = torch.optim.AdamW(
            [{"params": student_params, "lr": args.student_lr}, {"params": ctx_params, "lr": ctx_lr}],
            betas=(0.0, 0.999),
            weight_decay=0.0,
            fused=True,
        )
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

        def sync_tensor_list(tlist: list[torch.Tensor]) -> list[torch.Tensor]:
            if world <= 1:
                return tlist
            flat = torch._utils._flatten_dense_tensors(tlist)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world)
            return list(torch._utils._unflatten_dense_tensors(flat, tlist))

        rows = data.single[0]
        global_batch = args.batch * world
        spe = math.ceil(len(rows) / global_batch)
        stop = args.steps
        milestones = set(args.milestones) | {stop}
        step = 0
        best_h4_mse = float("inf")

        rng = np.random.default_rng([args.seed, rank, 3])
        fake_rng = np.random.default_rng([args.seed, rank, 9917])
        anc_rng = np.random.default_rng([args.seed, rank, 202612])
        torch.cuda.manual_seed(args.seed + 4999 * (rank + 1))

        if args.resume is not None:
            ck = load(args.resume)
            student_raw.load_state_dict(ck["online_student"])
            ema_student.load_state_dict(ck["student"])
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
            anc_rng.bit_generator.state = st["anc_numpy"]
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
                with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                    torch.cuda.manual_seed(args.seed + 95)
                    val0 = online_eval_h1_h4(
                        ema_ctx, ema_student, causal_teacher, idm, data, args.nfe, args.eval_rows, args.batch, args.seed, device
                    )
                with (args.out / "metrics.jsonl").open("a") as fp:
                    fp.write(json.dumps(dict(stage=f"sgf_plus_{args.anchor_mode}", step=0, **val0), allow_nan=False) + "\n")
                print(json.dumps(dict(step=0, validation=val0)), flush=True)
        if world > 1:
            dist.barrier()

        def run_critic_steps(num_steps: int) -> torch.Tensor:
            student_raw.requires_grad_(False)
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
                        "sgf_plus", ctx_raw, student_raw, data, chains_all, m_eff_all, device, nfe=args.nfe, for_training=False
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
                print(json.dumps(row0), flush=True)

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
            ctx_raw.requires_grad_(True)
            fake_raw.requires_grad_(False)
            student_opt.zero_grad(set_to_none=True)

            chains, m_eff = sample_rollout_chains(ids, sample_depths(rng, len(ids)), pred_table)
            w0, w1, a_win = generate_sgf_window(
                "sgf_plus", ctx_raw, student_raw, data, chains, m_eff, device, nfe=args.nfe, for_training=True
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                s_loss, l0_part, l1_part = sfdmd_student_loss(
                    bi_teacher, fake_raw, w0, w1, a_win, m_eff, tau_schedule=args.tau_schedule
                )

            s_loss.backward()
            sync_grads(all_gen_params)

            # Strict pre-flight runtime assertions on steps 1 & 2
            if step == 0:
                if student_raw.layers[0].qkv.weight.grad is None:
                    raise RuntimeError("Step-1 autograd check failed: student_raw.layers[0].qkv.weight.grad is None!")
                if ctx_raw.layers[0].qkv.weight.grad is None:
                    raise RuntimeError("Step-1 autograd check failed: ctx_raw.layers[0].qkv.weight.grad is None!")

            # Clean-frame encoder anchor with bounded gradient-norm balancing on `ctx_raw`
            anc_ids = anc_rng.choice(rows, size=args.anchor_batch, replace=False)
            z0_cl, z1_cl, a0_cl = data.batch(anc_ids, 1, device)
            anc_info = apply_balanced_encoder_anchor(
                anchor_mode=args.anchor_mode,
                anchor_lambda=args.anchor_lambda,
                anchor_max_ratio=args.anchor_max_ratio,
                ctx_net=ctx_raw,
                ctx_params=ctx_params,
                frozen_teacher=causal_teacher,
                z0_clean=z0_cl,
                z1_clean=z1_cl,
                a0_clean=a0_cl,
                device=device,
                sync_grad_list_fn=sync_tensor_list if world > 1 else None,
            )

            # Verify frozen teacher never accumulated grads and anchor behaves as mathematically expected
            if step in (0, 1):
                if any(p.grad is not None for p in causal_teacher.parameters()):
                    raise RuntimeError("Autograd leak: frozen causal_teacher accumulated gradient!")
                if step == 0 and args.anchor_mode in ("kv_norm", "func_fm") and anc_info["anchor_loss"] > 1e-5:
                    raise RuntimeError(f"Precision mismatch bug at step 1: {args.anchor_mode} loss={anc_info['anchor_loss']} != 0")
                if step == 1 and args.anchor_mode != "none":
                    if anc_info["anchor_loss"] <= 0.0 or anc_info["raw_anc_gnorm"] <= 0.0:
                        raise RuntimeError(f"Dead anchor gradient bug at step 2: {anc_info}")
                    if anc_info["eff_anc_gnorm"] > args.anchor_max_ratio * anc_info["sgf_ctx_gnorm"] + 1e-6:
                        raise RuntimeError(f"Anchor cap violated at step 2: {anc_info}")

            norm = torch.nn.utils.clip_grad_norm_(all_gen_params, 1.0, error_if_nonfinite=True)
            student_opt.step()
            student_opt.zero_grad(set_to_none=True)
            step += 1

            with torch.no_grad():
                torch._foreach_lerp_(ema_student_params, student_params, 1.0 - args.ema_decay)
                torch._foreach_lerp_(ema_ctx_params, ctx_params, 1.0 - args.ema_decay)

            if step == 1 or step == 2 or step % args.log_every == 0 or step == stop:
                stats = torch.stack(
                    [
                        s_loss.detach().float(),
                        l0_part.float(),
                        l1_part.float(),
                        torch.tensor(float(m_eff.mean()), device=device),
                        torch.tensor(anc_info["anchor_loss"], device=device),
                        torch.tensor(anc_info["sgf_ctx_gnorm"], device=device),
                        torch.tensor(anc_info["raw_anc_gnorm"], device=device),
                        torch.tensor(anc_info["eff_anc_gnorm"], device=device),
                        torch.tensor(anc_info["cos_sgf_anc"], device=device),
                    ]
                )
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
                        anchor_mode=args.anchor_mode,
                        anchor_lambda=args.anchor_lambda,
                        anchor_max_ratio=args.anchor_max_ratio,
                        epoch=step / spe,
                        dmd_loss=float(stats[0].item()),
                        w0_dmd_loss=float(stats[1].item()),
                        w1_dmd_loss=float(stats[2].item()),
                        fake_score_loss=float(fake_loss_val.item()),
                        mean_rollout_depth=float(stats[3].item()),
                        anchor_loss=float(stats[4].item()),
                        sgf_ctx_gnorm=float(stats[5].item()),
                        raw_anc_gnorm=float(stats[6].item()),
                        eff_anc_gnorm=float(stats[7].item()),
                        cos_sgf_anc=float(stats[8].item()),
                        grad_norm=float(norm.item()),
                        lr=args.student_lr,
                        ctx_lr=ctx_lr,
                        elapsed=elapsed,
                        s_per_update=elapsed / (step - resumed),
                        peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20,
                    )
                    if conflict_info is not None:
                        row["role_gradient_conflict"] = conflict_info
                    with (args.out / "train.jsonl").open("a") as fp:
                        fp.write(json.dumps(row, allow_nan=False) + "\n")
                    print(json.dumps(row), flush=True)

            if step in milestones:
                lrng = dict(
                    numpy=rng.bit_generator.state,
                    fake_numpy=fake_rng.bit_generator.state,
                    anc_numpy=anc_rng.bit_generator.state,
                    cuda=torch.cuda.get_rng_state(device),
                )
                allrng = [None for _ in range(world)]
                if world > 1:
                    dist.all_gather_object(allrng, lrng)
                else:
                    allrng = [lrng]

                if rank == 0:
                    # Also measure clean-frame KV norm drift & GT-FM MSE on `ema_ctx` at every milestone!
                    with torch.random.fork_rng(devices=[local]):
                        torch.cuda.manual_seed(args.seed + 95)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            val = online_eval_h1_h4(
                                ema_ctx, ema_student, causal_teacher, idm, data, args.nfe, args.eval_rows, args.batch, args.seed, device
                            )
                        val_ids = data.single[1][:128]
                        vz0, vz1, va0 = data.batch(val_ids, 1, device)
                        with torch.no_grad():
                            val_kv_drift = float(
                                compute_clean_encoder_anchor_loss("kv_norm", ema_ctx, causal_teacher, vz0, vz1, va0, device).item()
                            )
                            val_func_fm = float(
                                compute_clean_encoder_anchor_loss("func_fm", ema_ctx, causal_teacher, vz0, vz1, va0, device).item()
                            )
                            val_gt_fm = float(
                                compute_clean_encoder_anchor_loss("gt_fm", ema_ctx, causal_teacher, vz0, vz1, va0, device).item()
                            )
                        val["clean_encoder_drift"] = dict(
                            kv_norm_mse=val_kv_drift,
                            func_fm_mse=val_func_fm,
                            gt_fm_mse=val_gt_fm,
                        )
                    with (args.out / "metrics.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(stage=f"sgf_plus_{args.anchor_mode}", step=step, **val), allow_nan=False) + "\n")
                    print(json.dumps(dict(step=step, validation=val)), flush=True)

                    ema_sd = ema_student.state_dict()
                    ctx_sd = ema_ctx.state_dict()
                    state = dict(
                        student=ema_sd,
                        model=ema_sd,
                        context=ctx_sd,
                        mode="sgf_plus",
                        anchor_mode=args.anchor_mode,
                        nfe=args.nfe,
                        t_max=TEACHER_T_MAX,
                        online_student=student_raw.state_dict(),
                        online_context=ctx_raw.state_dict(),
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
                        mode="sgf_plus",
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
                            mode="sgf_plus",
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
