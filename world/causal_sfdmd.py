"""Ablation: Self-Forcing DMD using ONLY the 1-Frame Causal Teacher (skipping 2-Frame Bi-Teacher).

Tests whether 32-step non-blurry rollout comes merely from Self-Forcing rollout (feeding student-
generated z_hat_m into the 1-frame causal teacher's clean-assumed context) or specifically requires
the 2-frame Bidirectional Teacher p_bi(z_m, z_{m+1} | a_m) that jointly denoises both frames.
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

from .distill import export_student
from .sfdmd import build_predecessor_table, sample_rollout_chains
from .distill import sample_shifted_tau
from .distributed import ResidentReplay
from .model import Coverage, IDM, ImageDynamics
from .train import frozen, load, metrics


def rollout_to_context_and_next(
    context_net: ImageDynamics,
    student: ImageDynamics,
    data: ResidentReplay,
    chains: np.ndarray,
    m_eff: np.ndarray,
    device: str,
    with_student_grad: bool,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Unroll `m_eff` self-generated steps under no_grad to get `z_hat_m`, then generate `w1 = G_theta(z_hat_m, a_win)`."""
    bsz, width = chains.shape
    max_m = width - 1
    start_col = max_m - m_eff
    start_rows = chains[np.arange(bsz), start_col]
    z_init = data.images(data.obs[start_rows], device)
    all_actions = torch.from_numpy(data.actions[chains]).to(device=device, dtype=torch.float32)

    cur_z = z_init.clone()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled='cuda' in str(device), cache_enabled=True):
        for col in range(max_m):
            just_started = start_col == col
            if np.any(just_started):
                idx_js = torch.as_tensor(np.flatnonzero(just_started), device=device)
                cur_z.index_copy_(0, idx_js, z_init.index_select(0, idx_js))
            active_np = np.flatnonzero(start_col <= col)
            if len(active_np):
                idx_act = torch.as_tensor(active_np, device=device)
                z_sub = cur_z.index_select(0, idx_act)
                a_sub = all_actions.index_select(0, idx_act)[:, col : col + 1]
                kv_sub, _ = context_net.context(z_sub)
                z_next = student.generate(kv_sub, a_sub, torch.randn_like(z_sub))
                cur_z.index_copy_(0, idx_act, z_next)
        zero_m = m_eff == 0
        if np.any(zero_m):
            idx_z = torch.as_tensor(np.flatnonzero(zero_m), device=device)
            cur_z.index_copy_(0, idx_z, z_init.index_select(0, idx_z))
        kv_m, _ = context_net.context(cur_z.detach())

    a_win = all_actions[:, max_m : max_m + 1]
    grad_ctx = torch.enable_grad() if with_student_grad else torch.no_grad()
    with grad_ctx:
        w1 = student.generate(kv_m, a_win, torch.randn_like(cur_z))
    return kv_m, w1, a_win


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--causal-teacher", type=Path, required=True)
    p.add_argument("--student-init", type=Path, required=True)
    p.add_argument("--aux", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--k-max", type=int, default=31)
    p.add_argument("--student-lr", type=float, default=8e-6)
    p.add_argument("--fake-lr", type=float, default=1e-5)
    p.add_argument("--fake-ratio", type=int, default=5)
    p.add_argument("--critic-warmup", type=int, default=50)
    p.add_argument("--ema-decay", type=float, default=0.995)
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

        student_raw = ImageDynamics().to(device)
        init_ck = load(args.student_init)
        student_raw.load_state_dict(init_ck["student"] if "student" in init_ck else init_ck["model"])
        del init_ck
        student_raw.train().requires_grad_(True)
        ema_student = copy.deepcopy(student_raw).eval().requires_grad_(False)
        fake_raw = copy.deepcopy(causal_teacher).train().requires_grad_(True)

        student_params = list(student_raw.parameters())
        ema_params = list(ema_student.parameters())
        fake_params = list(fake_raw.parameters())
        student_opt = torch.optim.AdamW(student_params, lr=args.student_lr, betas=(0.0, 0.999), weight_decay=0.0, fused=True)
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

        net = dict(teacher=causal_teacher, student=ema_student, idm=idm, coverage=cov)
        eval_cfg = argparse.Namespace(stage="dmd", eval_split=1, eval_rows=args.eval_rows, batch=args.batch, seed=args.seed, nfe=8, device=device)

        rows = data.single[0]
        global_batch = args.batch * world
        spe = math.ceil(len(rows) / global_batch)
        stop = args.steps
        milestones = set(args.milestones) | {stop}
        step = 0
        best_h4_mse = float("inf")

        rng = np.random.default_rng([args.seed, rank, 7])
        fake_rng = np.random.default_rng([args.seed, rank, 8819])
        torch.cuda.manual_seed(args.seed + 6113 * (rank + 1))

        n_depths = args.k_max + 1

        def sample_depths(np_rng: np.random.Generator, bsz: int) -> np.ndarray:
            base = (np.arange(bsz) + int(np_rng.integers(0, n_depths))) % n_depths
            return np_rng.permutation(base).astype(np.int64)

        def run_critic_steps(num_steps: int) -> torch.Tensor:
            student_raw.requires_grad_(False)
            fake_raw.requires_grad_(True)
            acc = torch.zeros((), device=device)
            for _ in range(num_steps):
                fake_opt.zero_grad(set_to_none=True)
                f_ids = fake_rng.choice(rows, size=args.batch, replace=False)
                f_depths = sample_depths(fake_rng, len(f_ids))
                chains, m_eff = sample_rollout_chains(f_ids, f_depths, pred_table)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    kv_m, w1, a_win = rollout_to_context_and_next(
                        causal_teacher, student_raw, data, chains, m_eff, device, with_student_grad=False
                    )
                    tau = sample_shifted_tau(len(w1), device)
                    eta = torch.randn_like(w1)
                    noisy1 = torch.lerp(w1.detach(), eta, tau)
                    fv = fake_raw.velocity(kv_m, noisy1, tau.flatten(), a_win)
                    floss = F.mse_loss(fv, eta - w1.detach())
                floss.backward()
                sync_grads(fake_params)
                torch.nn.utils.clip_grad_norm_(fake_params, 1.0, error_if_nonfinite=True)
                fake_opt.step()
                acc += floss.detach().float() / num_steps
                del floss, kv_m, w1, a_win
            fake_opt.zero_grad(set_to_none=True)
            if world > 1:
                dist.all_reduce(acc, op=dist.ReduceOp.SUM)
                acc.div_(world)
            return acc

        if args.critic_warmup > 0:
            warm_loss = run_critic_steps(args.critic_warmup)
            if rank == 0:
                print(json.dumps(dict(step=0, critic_warmup=args.critic_warmup, fake_score_loss=float(warm_loss.item()))), flush=True)

        began = time.monotonic()
        while step < stop:
            epoch, slot = divmod(step, spe)
            if slot == 0 or step == 0:
                order = np.random.default_rng(args.seed + epoch).permutation(rows)
            full = order[slot * len(rows) // spe : (slot + 1) * len(rows) // spe]
            ids = full[rank::world]

            fake_loss_val = run_critic_steps(args.fake_ratio)

            student_raw.requires_grad_(True)
            fake_raw.requires_grad_(False)
            student_opt.zero_grad(set_to_none=True)

            s_depths = sample_depths(rng, len(ids))
            chains, m_eff = sample_rollout_chains(ids, s_depths, pred_table)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                kv_m, w1, a_win = rollout_to_context_and_next(
                    causal_teacher, student_raw, data, chains, m_eff, device, with_student_grad=True
                )
                tau = sample_shifted_tau(len(w1), device)
                eta = torch.randn_like(w1)
                noisy1 = torch.lerp(w1.detach(), eta, tau)
                with torch.no_grad():
                    real_v = causal_teacher.velocity(kv_m, noisy1, tau.flatten(), a_win)
                    fake_v = fake_raw.velocity(kv_m, noisy1, tau.flatten(), a_win)
                    delta = tau * (real_v - fake_v)
                s_loss = 0.5 * F.mse_loss(w1.float(), (w1.float() - delta.float()).detach())

            s_loss.backward()
            sync_grads(student_params)
            norm = torch.nn.utils.clip_grad_norm_(student_params, 1.0, error_if_nonfinite=True)
            student_opt.step()
            student_opt.zero_grad(set_to_none=True)
            step += 1

            with torch.no_grad():
                torch._foreach_lerp_(ema_params, student_params, 1.0 - args.ema_decay)

            if step == 1 or step % args.log_every == 0 or step == stop:
                if rank == 0:
                    elapsed = time.monotonic() - began
                    row = dict(
                        step=step,
                        dmd_loss=float(s_loss.detach().item()),
                        fake_score_loss=float(fake_loss_val.item()),
                        grad_norm=float(norm.item()),
                        elapsed=elapsed,
                        s_per_update=elapsed / step,
                    )
                    with (args.out / "train.jsonl").open("a") as fp:
                        fp.write(json.dumps(row, allow_nan=False) + "\n")
                    print(json.dumps(row), flush=True)

            if step in milestones:
                if rank == 0:
                    with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                        torch.cuda.manual_seed(args.seed + 95)
                        val = metrics(eval_cfg, data, net)
                    with (args.out / "metrics.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(stage="causal_sf_dmd", step=step, **val), allow_nan=False) + "\n")
                    ema_sd = ema_student.state_dict()
                    state = dict(student=ema_sd, model=ema_sd, step=step, teacher_step=teacher_step)
                    tmp = args.out / "latest.tmp"
                    torch.save(state, tmp)
                    tmp.replace(args.out / "latest.pt")
                    ms_path = args.out / f"step_{step:07d}.pt"
                    if not ms_path.exists():
                        os.link(args.out / "latest.pt", ms_path)
                    export_student(state, args.causal_teacher, args.out / f"student_s{step:04d}.pt")
                    if float(val["h4"]["correct_mse"]) <= best_h4_mse:
                        best_h4_mse = float(val["h4"]["correct_mse"])
                        export_student(state, args.causal_teacher, args.out / "student.pt")
                if world > 1:
                    dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
