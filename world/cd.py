"""Stage 2: Teacher-Forcing Consistency Distillation (TF-CD) for the 1-step PushT world model.

Distills the frozen causal Flow-Matching teacher `selected_fm.pt` into a 1-step consistency
student `ImageDynamics` under Teacher-Forcing context `kv = teacher.context(z_t)`:
1. Exact Rectified-Flow consistency parameterization:
       F_theta(kv, x_s, s, a) = x_s - s * student.velocity(kv, x_s, s, a)
   which satisfies the exact boundary condition F_theta(kv, x_0, 0, a) == x_0 at s = 0,
   and equals `student.generate(kv, a, eps)` identically at s = 1.0 (zero inference wrapper).
2. Discretizes s in [0, 1] into N=16 intervals (with 2-substep teacher PF-ODE integration per
   interval and teacher time query clamped to its trained [0.02, 0.98] support).
3. Uses fast target EMA (decay=0.95) for consistency bootstrap targets F_{theta^-}(x_{s_{n-1}}, s_{n-1})
   so information propagates from s=0 -> s=1 within ~300 updates, plus a separate smooth
   evaluation EMA (decay=0.995) for validation and checkpoint export.
4. Optimizes iCT Pseudo-Huber consistency loss in latent x0 space without any fake-score critic,
   pixel decoding, IDM loss, or multi-step rollout hacks.
"""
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
from torch.nn.parallel import DistributedDataParallel

from .distill import TEACHER_T_MAX, align_student_time_boundary
from .distributed import ResidentReplay
from .model import Coverage, IDM, ImageDynamics
from .train import frozen, load, metrics

TEACHER_T_MIN = 0.02


def consistency_fn(
    student: ImageDynamics,
    kv: list[tuple[torch.Tensor, torch.Tensor]],
    x_s: torch.Tensor,
    s: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Rectified-Flow consistency map F(x_s, s) = x_s - s * v(x_s, s)."""
    s4 = s.reshape(-1, 1, 1, 1)
    v = student.velocity(kv, x_s, s.flatten(), actions)
    return x_s.float() - s4.float() * v.float()


@torch.no_grad()
def teacher_ode_step(
    teacher: ImageDynamics,
    kv: list[tuple[torch.Tensor, torch.Tensor]],
    x_s: torch.Tensor,
    s_hi: torch.Tensor,
    s_lo: torch.Tensor,
    actions: torch.Tensor,
    substeps: int = 2,
) -> torch.Tensor:
    """Integrate the frozen FM teacher PF-ODE from s_hi down to s_lo using `substeps` Euler steps."""
    cur = x_s
    ds = (s_hi - s_lo) / substeps
    ds4 = ds.reshape(-1, 1, 1, 1)
    for k in range(substeps):
        s_cur = s_hi - k * ds
        q = s_cur.clamp(TEACHER_T_MIN, TEACHER_T_MAX)
        v = teacher.velocity(kv, cur, q, actions)
        cur = cur - ds4 * v
    return cur


class CDStudentWrapper(torch.nn.Module):
    def __init__(self, student: ImageDynamics):
        super().__init__()
        self.student = student

    def forward(
        self,
        kv: list[tuple[torch.Tensor, torch.Tensor]],
        x_s: torch.Tensor,
        s: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        return consistency_fn(self.student, kv, x_s, s, actions)


def export_student(checkpoint: dict, teacher_path: Path, destination: Path) -> None:
    with teacher_path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    pending = destination.with_suffix(".tmp")
    torch.save(
        dict(
            student=checkpoint["student"],
            step=checkpoint["step"],
            teacher_step=checkpoint["teacher_step"],
            inference_teacher_sha256=fingerprint,
            method="tf_cd",
        ),
        pending,
    )
    pending.replace(destination)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--aux", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=64, help="Per-GPU batch size")
    p.add_argument("--cd-bins", type=int, default=16, help="Number of consistency discretization intervals N")
    p.add_argument("--ode-substeps", type=int, default=2, help="Teacher ODE substeps per interval (N*substeps effective NFE)")
    p.add_argument("--huber-c", type=float, default=0.03, help="Pseudo-Huber threshold c in RMS latent units")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--target-ema", type=float, default=0.95, help="Bootstrap target network EMA decay")
    p.add_argument("--eval-ema", type=float, default=0.995, help="Evaluation / checkpoint EMA decay")
    p.add_argument("--milestones", type=int, nargs="+", default=[500, 1000, 2000, 3000, 4000])
    p.add_argument("--log-every", type=int, default=50)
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
        aux_ck = load(args.aux)
        idm = frozen(IDM()).to(device)
        cov = frozen(Coverage()).to(device)
        idm.load_state_dict(aux_ck["idm"])
        cov.load_state_dict(aux_ck["coverage"])
        del aux_ck

        teacher = ImageDynamics()
        t_ck = load(args.teacher)
        teacher.load_state_dict(t_ck["model"])
        teacher_step = t_ck["step"]
        del t_ck
        teacher = frozen(teacher).to(device)

        student_raw = copy.deepcopy(teacher).train().requires_grad_(True)
        align_student_time_boundary(student_raw, teacher)
        target_student = copy.deepcopy(student_raw).eval().requires_grad_(False)
        ema_student = copy.deepcopy(student_raw).eval().requires_grad_(False)

        wrapper = CDStudentWrapper(student_raw).to(device)
        runner = (
            DistributedDataParallel(wrapper, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
            if world > 1
            else wrapper
        )
        raw_params = list(student_raw.parameters())
        target_params = list(target_student.parameters())
        ema_params = list(ema_student.parameters())
        opt = torch.optim.AdamW(raw_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)

        net = dict(teacher=teacher, student=ema_student, idm=idm, coverage=cov)
        eval_cfg = argparse.Namespace(stage="dmd", eval_split=1, eval_rows=args.eval_rows, batch=args.batch, seed=args.seed, nfe=8, device=device)

        rows = data.single[0]
        global_batch = args.batch * world
        spe = math.ceil(len(rows) / global_batch)
        stop = args.steps
        milestones = set(args.milestones) | {stop}
        step = 0
        best_h4_mse = float("inf")

        rng = np.random.default_rng([args.seed, rank, 2])
        torch.cuda.manual_seed(args.seed + 3571 * (rank + 1))

        if args.resume is not None:
            ck = load(args.resume)
            student_raw.load_state_dict(ck["online_student"])
            target_student.load_state_dict(ck["target_student"])
            ema_student.load_state_dict(ck["student"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            best_h4_mse = ck.get("best_h4_mse", float("inf"))
            st = ck["rank_rng"][rank]
            rng.bit_generator.state = st["numpy"]
            torch.cuda.set_rng_state(st["cuda"], device)
            del ck

        cfg_dict = {k: (str(v.resolve()) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        cfg_dict.update(world=world, global_batch=global_batch, steps_per_epoch=spe, teacher_step=teacher_step)
        if rank == 0:
            (args.out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
            if step == 0:
                with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                    torch.cuda.manual_seed(args.seed + 95)
                    val0 = metrics(eval_cfg, data, net)
                with (args.out / "metrics.jsonl").open("a") as fp:
                    fp.write(json.dumps(dict(stage="tf_cd", step=0, **val0), allow_nan=False) + "\n")
                print(json.dumps(dict(step=0, validation=val0)), flush=True)
        if world > 1:
            dist.barrier()

        resumed = step
        began = time.monotonic()
        n_bins = args.cd_bins
        c2 = args.huber_c ** 2

        while step < stop:
            epoch, slot = divmod(step, spe)
            if slot == 0 or step == resumed:
                order = np.random.default_rng(args.seed + epoch).permutation(rows)
            full = order[slot * len(rows) // spe : (slot + 1) * len(rows) // spe]
            ids = full[rank::world]
            z0, z1, a = data.batch(ids, 1, device)
            bsz = len(z0)

            if step + 1 <= args.warmup:
                lr = args.lr * (step + 1) / max(args.warmup, 1)
            else:
                prog = (step + 1 - args.warmup) / max(1, stop - args.warmup)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g in opt.param_groups:
                g["lr"] = lr

            # Sample stratified interval index n in {1, ..., N} across the minibatch for low variance
            perm_n = (torch.arange(bsz, device=device) + torch.randint(0, n_bins, (1,), device=device)) % n_bins + 1
            perm_n = perm_n[torch.randperm(bsz, device=device)]
            s_hi = perm_n.float() / n_bins
            s_lo = (perm_n - 1).float() / n_bins

            eps = torch.randn_like(z1)
            x_hi = torch.lerp(z1, eps, s_hi[:, None, None, None])

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                kv, _ = teacher.context(z0)
                x_lo = teacher_ode_step(teacher, kv, x_hi, s_hi, s_lo, a, substeps=args.ode_substeps)
                # At s_lo == 0 (n == 1), F(x_0, 0) == x_0 identically; for n > 1, query target_student
                x0_target = x_lo.float().clone()
                pos = perm_n > 1
                if pos.any():
                    sub_kv = [(k[pos], v[pos]) for k, v in kv]
                    x0_target[pos] = consistency_fn(target_student, sub_kv, x_lo[pos], s_lo[pos], a[pos])

            with torch.autocast("cuda", dtype=torch.bfloat16):
                x0_online = runner(kv, x_hi, s_hi, a)
                mse_per = (x0_online - x0_target.detach()).square().flatten(1).mean(1)
                huber_per = (mse_per + c2).sqrt() - args.huber_c
                raw_loss = huber_per.mean()
                loss = raw_loss * (bsz * world / len(full))

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(raw_params, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            with torch.no_grad():
                torch._foreach_lerp_(target_params, raw_params, 1.0 - args.target_ema)
                torch._foreach_lerp_(ema_params, raw_params, 1.0 - args.eval_ema)

            if step == 1 or step % args.log_every == 0 or step == stop:
                stats = torch.stack([raw_loss.detach().float(), mse_per.detach().mean().float()])
                if world > 1:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                stats = stats / world
                if rank == 0:
                    elapsed = time.monotonic() - began
                    row = dict(
                        step=step,
                        epoch=step / spe,
                        huber_loss=float(stats[0].item()),
                        cd_mse=float(stats[1].item()),
                        grad_norm=float(norm.item()),
                        lr=lr,
                        elapsed=elapsed,
                        s_per_update=elapsed / (step - resumed),
                        peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20,
                    )
                    with (args.out / "train.jsonl").open("a") as fp:
                        fp.write(json.dumps(row, allow_nan=False) + "\n")
                    print(json.dumps(row), flush=True)

            if step in milestones:
                lrng = dict(numpy=rng.bit_generator.state, cuda=torch.cuda.get_rng_state(device))
                allrng = [None for _ in range(world)]
                if world > 1:
                    dist.all_gather_object(allrng, lrng)
                else:
                    allrng = [lrng]

                if rank == 0:
                    with torch.random.fork_rng(devices=[local]), torch.autocast("cuda", dtype=torch.bfloat16):
                        torch.cuda.manual_seed(args.seed + 95)
                        val = metrics(eval_cfg, data, net)
                    with (args.out / "metrics.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(stage="tf_cd", step=step, **val), allow_nan=False) + "\n")
                    print(json.dumps(dict(step=step, validation=val)), flush=True)

                    ema_sd = ema_student.state_dict()
                    state = dict(
                        student=ema_sd,
                        model=ema_sd,
                        online_student=student_raw.state_dict(),
                        target_student=target_student.state_dict(),
                        step=step,
                        best_h4_mse=best_h4_mse,
                        optimizer=opt.state_dict(),
                        rank_rng=allrng,
                        config=cfg_dict,
                        teacher_step=teacher_step,
                    )
                    tmp = args.out / "latest.tmp"
                    torch.save(state, tmp)
                    tmp.replace(args.out / "latest.pt")
                    ms_path = args.out / f"step_{step:07d}.pt"
                    if not ms_path.exists():
                        os.link(args.out / "latest.pt", ms_path)
                    # Export standalone student.pt for each milestone + best H4 validation
                    export_student(state, args.teacher, args.out / f"student_s{step:04d}.pt")
                    h4_mse = float(val["h4"]["correct_mse"])
                    if h4_mse <= best_h4_mse:
                        best_h4_mse = h4_mse
                        export_student(state, args.teacher, args.out / "student.pt")
                if world > 1:
                    dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
