"""Clean two-timescale (5:1) Rectified-Flow DMD2 distillation for the 1-step PushT world model.

First-principles Rectified-Flow DMD2 without pixel, IDM, STE, or multi-step rollout hacks:
1. Boundary alignment: aligns the 1-step student's t=1.0 time embedding at initialization to the
   teacher's trained upper support boundary t=0.98 (corrupt() trains on [0.02, 0.98]).
2. Critic warmup & 5:1 TTUR: 50 critic-only updates before generator step 1, then 5 fake-score
   updates per generator update using separate AdamW(lr=1e-5, betas=(0.0, 0.999), weight_decay=0.0).
3. Exact Rectified-Flow x0 displacement: delta = tau * (v_real - v_fake) on shifted timesteps
   tau = 3u / (1 + 2u) in [0.02, 0.98], avoiding static-background 1/scale amplification.
4. Exponential moving average (EMA, decay=0.995) of student parameters for validation & export.
"""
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

from .distributed import ResidentReplay
from .model import Coverage, IDM, ImageDynamics
from .paths import AUX, CHECKPOINTS, DATA, LABELS, PHYSICS
from .train import frozen, load, metrics

MILESTONES = (250, 500, 1000, 2000)
LOGICAL_SHARDS = 3
TEACHER_T_MAX = 0.98


def align_student_time_boundary(student: ImageDynamics, teacher: ImageDynamics) -> None:
    """Map the 1-step student's t=1.0 query to the teacher's trained upper support t=0.98."""
    device = next(student.parameters()).device
    with torch.no_grad():
        e_tmax = teacher._time(torch.tensor([TEACHER_T_MAX], device=device))[0]
        e_one = teacher._time(torch.tensor([1.0], device=device))[0]
        student.time[-1].bias.add_(e_tmax - e_one)


def sample_shifted_tau(batch_size: int, device: torch.device | str) -> torch.Tensor:
    """Rectified-Flow shift=3 timestep schedule clamped to the teacher's [0.02, 0.98] support."""
    u = torch.rand((batch_size, 1, 1, 1), device=device)
    return (3.0 * u / (1.0 + 2.0 * u)).clamp_(0.02, TEACHER_T_MAX)


def fake_score_loss(teacher, student, fake, batch):
    """Flow-matching velocity regression on detached 1-step student samples."""
    z, _, controls = batch
    if controls.shape[1:] != (1, 2):
        raise ValueError("One recorded action is required per distilled frame")
    with torch.no_grad():
        kv, _ = teacher.context(z)
        pred = student.generate(kv, controls, torch.randn_like(z))
    tau = sample_shifted_tau(len(z), z.device)
    eta = torch.randn_like(pred)
    noisy = torch.lerp(pred.detach(), eta, tau)
    fake_v = fake.velocity(kv, noisy, tau.flatten(), controls)
    return F.mse_loss(fake_v, eta - pred.detach())


def student_objective(cfg, teacher, student, fake, batch):
    """Pure Rectified-Flow DMD2 x0-space score matching (plus optional paired ODE anchor)."""
    z, _, controls = batch
    if controls.shape[1:] != (1, 2):
        raise ValueError("One recorded action is required per distilled frame")
    with torch.no_grad():
        kv, _ = teacher.context(z)
    source = torch.randn_like(z)
    pred = student.generate(kv, controls, source)

    tau = sample_shifted_tau(len(z), z.device)
    eta = torch.randn_like(pred)
    noisy = torch.lerp(pred.detach(), eta, tau)

    with torch.no_grad():
        fake_v = fake.velocity(kv, noisy, tau.flatten(), controls)
        real_v = teacher.velocity(kv, noisy, tau.flatten(), controls)
        # Rectified Flow: x_tau = (1 - tau) x0 + tau eta => x0_fake - x0_real = tau * (real_v - fake_v),
        # already in exact latent x0 units without dividing by static-background L1 error.
        delta = tau * (real_v - fake_v)

        pair_target = None
        if cfg.paired_weight > 0.0:
            n_pair = math.ceil(len(z) / cfg.paired_every)
            small_kv = [(k[:n_pair], v[:n_pair]) for k, v in kv]
            pair_target = source[:n_pair].clone()
            ts = torch.linspace(TEACHER_T_MAX, 0.02, cfg.paired_nfe, device=z.device)
            dt = TEACHER_T_MAX / cfg.paired_nfe
            for tv in ts:
                now = pair_target.new_full((n_pair,), float(tv.item()))
                pair_target = pair_target - teacher.velocity(small_kv, pair_target, now, controls[:n_pair]) * dt

    dmd = 0.5 * F.mse_loss(pred, (pred - delta).detach())
    pair = (
        cfg.paired_weight * F.mse_loss(pred[: len(pair_target)], pair_target)
        if pair_target is not None
        else pred.new_zeros(())
    )
    return dmd + pair, (dmd, pair)


def log(out, name, row):
    with (out / name).open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def export_student(checkpoint, teacher, destination):
    with teacher.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    pending = destination.with_suffix(".tmp")
    torch.save(
        dict(
            student=checkpoint["student"],
            step=checkpoint["step"],
            teacher_step=checkpoint["teacher_step"],
            inference_teacher_sha256=fingerprint,
        ),
        pending,
    )
    pending.replace(destination)


def distill(args):
    profile = args.mode == "profile"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop = 3 if profile else args.until
    ckfile = out / "latest.pt"
    if (out / f"step_{stop:07d}.pt").exists() or (ckfile.exists() and not args.resume):
        raise FileExistsError("Requested DMD output already exists")

    cfg = argparse.Namespace(
        data=args.data,
        out=out,
        teacher=args.teacher,
        aux=args.aux,
        stage="dmd",
        resident=True,
        batch=args.batch,
        lr=args.lr,
        fake_lr=args.lr,
        fake_ratio=args.fake_ratio,
        critic_warmup=2 if profile else args.critic_warmup,
        ema_decay=args.ema_decay,
        seed=4271,
        nfe=8,
        eval_split=1,
        paired_weight=args.paired_weight,
        paired_nfe=8,
        paired_every=4,
        eval_rows=4 if profile else 256,
        log_every=1 if profile else 50,
    )
    cfg.device = "cuda:0"
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank_id = int(os.environ.get("RANK", "0"))
    use_ddp = world_size > 1
    if LOGICAL_SHARDS % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide LOGICAL_SHARDS={LOGICAL_SHARDS}")
    if use_ddp:
        dist.init_process_group("nccl")
        cfg.device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank if use_ddp else 0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    began = time.monotonic()

    data = ResidentReplay(cfg.data, cfg.device, cfg.resident)
    aux = load(cfg.aux)
    net = {"idm": IDM(), "coverage": Coverage()}
    for k, m in net.items():
        m.load_state_dict(aux[k])
        frozen(m).to(cfg.device)
    del aux

    teacher = ImageDynamics()
    teacher_checkpoint = load(cfg.teacher)
    teacher.load_state_dict(teacher_checkpoint["model"])
    teacher_step = teacher_checkpoint["step"]
    del teacher_checkpoint

    net["teacher"] = frozen(teacher).to(cfg.device)
    student_raw = copy.deepcopy(net["teacher"]).train().requires_grad_(True)
    align_student_time_boundary(student_raw, net["teacher"])
    ema_student = copy.deepcopy(student_raw).eval().requires_grad_(False)
    fake_raw = copy.deepcopy(net["teacher"]).train().requires_grad_(True)

    # Validation and exported checkpoints evaluate the smooth EMA student
    net["student"] = ema_student
    net["fake"] = fake_raw

    student_params = list(student_raw.parameters())
    ema_params = list(ema_student.parameters())
    fake_params = list(fake_raw.parameters())
    student_opt = torch.optim.AdamW(student_params, lr=cfg.lr, betas=(0.0, 0.999), weight_decay=0.0, fused=True)
    fake_opt = torch.optim.AdamW(fake_params, lr=cfg.fake_lr, betas=(0.0, 0.999), weight_decay=0.0, fused=True)

    rows = data.single[0]
    spe = math.ceil(len(rows) / (LOGICAL_SHARDS * cfg.batch))
    s = {k: (str(v.resolve()) if isinstance(v, Path) else v) for k, v in vars(cfg).items()}
    s.update(
        world=LOGICAL_SHARDS,
        physical_world=world_size,
        global_batch=LOGICAL_SHARDS * cfg.batch,
        steps_per_epoch=spe,
        checkpoint_steps=[3] if profile else list(MILESTONES),
    )
    rng = [
        dict(
            numpy=np.random.default_rng([cfg.seed, r, 1]).bit_generator.state,
            cuda=torch.Generator(device=cfg.device).manual_seed(cfg.seed + 2719 * (r + 1)).get_state(),
        )
        for r in range(LOGICAL_SHARDS)
    ]
    fake_rng = np.random.default_rng([cfg.seed, 9917])
    start = 0

    if args.resume:
        ck = load(ckfile)
        for k in (
            "world", "batch", "data", "teacher", "aux", "seed",
            "lr", "fake_lr", "fake_ratio", "critic_warmup", "ema_decay", "paired_weight",
        ):
            if ck["config"][k] != s[k]:
                raise ValueError(f"Resume differs for {k}")
        student_raw.load_state_dict(ck["online_student"])
        ema_student.load_state_dict(ck["student"])
        fake_raw.load_state_dict(ck["fake"])
        student_opt.load_state_dict(ck["student_optimizer"])
        fake_opt.load_state_dict(ck["fake_optimizer"])
        rng = ck["rank_rng"]
        fake_rng.bit_generator.state = ck["fake_rng"]
        start = ck["step"]
        if len(rng) != LOGICAL_SHARDS or start >= stop:
            raise ValueError("Invalid continuation")
        if rank_id == 0 and start >= args.select and not (out / "student.pt").exists():
            selected = ck if start == args.select else load(out / f"step_{args.select:07d}.pt")
            export_student(selected, args.teacher, out / "student.pt")
            del selected
        del ck

    shards_per_rank = LOGICAL_SHARDS // world_size
    local_shards = range(rank_id * shards_per_rank, (rank_id + 1) * shards_per_rank)

    if rank_id == 0:
        (out / "config.json").write_text(json.dumps(dict(s, total_steps=stop), indent=2) + "\n")

    def sync_grads(params):
        if not use_ddp:
            return
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        for p, synced in zip(params, torch._utils._unflatten_dense_tensors(flat, grads)):
            if p.grad is None:
                p.grad = synced
            else:
                p.grad.copy_(synced)

    def run_critic_steps(num_steps: int) -> torch.Tensor:
        student_raw.requires_grad_(False)
        fake_raw.requires_grad_(True)
        acc = torch.zeros((), device=cfg.device)
        batch_len = LOGICAL_SHARDS * cfg.batch
        for _ in range(num_steps):
            fake_opt.zero_grad(set_to_none=True)
            fake_ids = fake_rng.choice(rows, size=batch_len, replace=False)
            for rank in local_shards:
                shard_ids = fake_ids[rank::LOGICAL_SHARDS]
                weight = len(shard_ids) / len(fake_ids)
                main_batch = data.batch(shard_ids, 1, cfg.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    floss = fake_score_loss(net["teacher"], student_raw, fake_raw, main_batch)
                acc += floss.detach().float() * (weight / num_steps)
                (floss * weight).backward()
                del floss, main_batch
            sync_grads(fake_params)
            torch.nn.utils.clip_grad_norm_(fake_params, 1.0, error_if_nonfinite=True)
            fake_opt.step()
        fake_opt.zero_grad(set_to_none=True)
        if use_ddp:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        return acc

    keys = ("dmd", "weighted_teacher_pair", "fake_score", "total")
    previous = start
    segment = began
    updates_began = time.monotonic()
    pending = []

    try:
        # Critic-only warmup before generator step 1 so `fake` fits the aligned 1-step student
        if start == 0 and cfg.critic_warmup > 0:
            warm_loss = run_critic_steps(cfg.critic_warmup)
            if rank_id == 0:
                log(out, "train.jsonl", dict(step=0, critic_warmup=cfg.critic_warmup, fake_score_loss=warm_loss.item()))

        for step in range(start + 1, stop + 1):
            epoch, slot = divmod(step - 1, spe)
            if step == start + 1 or slot == 0:
                order = np.random.default_rng(cfg.seed + epoch).permutation(rows)
            full = order[slot * len(rows) // spe : (slot + 1) * len(rows) // spe]

            # Phase 1: `fake_ratio` (default 5) fake-score updates tracking the current student
            fake_loss_acc = run_critic_steps(cfg.fake_ratio)

            # Phase 2: 1 generator/student update against the refreshed fake-score network
            student_raw.requires_grad_(True)
            fake_raw.requires_grad_(False)
            student_opt.zero_grad(set_to_none=True)
            summed = torch.zeros(4, device=cfg.device)
            for rank in local_shards:
                ids = full[rank::LOGICAL_SHARDS]
                weight = len(ids) / len(full)
                torch.cuda.set_rng_state(rng[rank]["cuda"], cfg.device)
                batch = data.batch(ids, 1, cfg.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, (dmd_part, pair_part) = student_objective(
                        cfg, net["teacher"], student_raw, fake_raw, batch
                    )
                total = loss.detach().float()
                summed += weight * torch.stack([dmd_part.detach().float(), pair_part.detach().float(), fake_loss_acc, total])
                (loss * weight).backward()
                rng[rank]["cuda"] = torch.cuda.get_rng_state(cfg.device)
                del loss, batch

            sync_grads(student_params)
            if use_ddp:
                dist.all_reduce(summed, op=dist.ReduceOp.SUM)
            norm = torch.nn.utils.clip_grad_norm_(student_params, 1.0, error_if_nonfinite=True)
            student_opt.step()
            student_opt.zero_grad(set_to_none=True)
            fake_raw.requires_grad_(True)

            # Since student starts aligned at t=0.98 (89/95 visible T at step 0), constant EMA 0.995 is clean from step 1
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, student_params, 1.0 - cfg.ema_decay)

            if rank_id == 0:
                pending.append((step, summed))
                if step % cfg.log_every == 0 or step == stop or step == start + 1:
                    values = torch.stack([x for _, x in pending]).cpu().tolist()
                    with (out / "loss_components.jsonl").open("a") as f:
                        for (t_step, _), v in zip(pending, values):
                            f.write(json.dumps(dict(step=t_step, **dict(zip(keys, v))), allow_nan=False) + "\n")
                    pending.clear()
                    elapsed = time.monotonic() - updates_began
                    row = dict(
                        step=step,
                        loss=values[-1][-1],
                        dmd_loss=values[-1][0],
                        paired_loss=values[-1][1],
                        fake_score_loss=values[-1][2],
                        fake_ratio=cfg.fake_ratio,
                        epoch=step / spe,
                        grad_norm=norm.item(),
                        lr=cfg.lr,
                        elapsed=elapsed,
                        s_per_update=elapsed / (step - start),
                        rows_per_second=(step - start) * len(rows) / spe / elapsed,
                        peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20,
                        real_training_env_steps=0,
                    )
                    log(out, "train.jsonl", row)
                    print(json.dumps(row), flush=True)

            if step == stop or step in MILESTONES:
                if use_ddp:
                    local_slice = {r: rng[r] for r in local_shards}
                    dist.all_gather_object(all_slice_list := [None] * world_size, local_slice)
                    merged_rng = list(rng)
                    for d in all_slice_list:
                        for r_idx, r_val in d.items():
                            merged_rng[r_idx] = r_val
                else:
                    merged_rng = rng

                if rank_id == 0:
                    with torch.random.fork_rng(devices=[local_rank if use_ddp else 0]), torch.autocast("cuda", dtype=torch.bfloat16):
                        torch.cuda.manual_seed(cfg.seed + 95)
                        val = metrics(cfg, data, net)
                    ema_sd = ema_student.state_dict()
                    state = dict(
                        student=ema_sd,
                        model=ema_sd,
                        online_student=student_raw.state_dict(),
                        fake=fake_raw.state_dict(),
                        step=step,
                        rank_rng=merged_rng,
                        fake_rng=fake_rng.bit_generator.state,
                        student_optimizer=student_opt.state_dict(),
                        fake_optimizer=fake_opt.state_dict(),
                        config=s,
                        init_record=None,
                        teacher_step=teacher_step,
                    )
                    tmp = out / "latest.tmp"
                    torch.save(state, tmp)
                    tmp.replace(ckfile)
                    os.link(ckfile, out / f"step_{step:07d}.pt")
                    if not profile and step == args.select:
                        export_student(state, args.teacher, out / "student.pt")
                    log(out, "metrics.jsonl", dict(stage="dmd", step=step, **val))
                    now = time.monotonic()
                    log(
                        out,
                        "dmd_wall.jsonl",
                        dict(
                            from_update=previous,
                            to_update=step,
                            wall_seconds=now - segment,
                            checkpoint=str(out / f"step_{step:07d}.pt"),
                            physical_gpus=world_size,
                        ),
                    )
                    previous = step
                    segment = now
                if use_ddp:
                    dist.barrier()
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for name, help_text in (
        ("train", "Train and export a 1-step student via pure 5:1 Rectified-Flow DMD2"),
        ("profile", "Run three logical two-timescale updates"),
    ):
        run = modes.add_parser(name, help=help_text)
        run.add_argument("--until", type=int, choices=MILESTONES, default=1000)
        run.add_argument("--select", type=int, choices=MILESTONES, default=500)
        run.add_argument("--batch", type=int, default=32, help="Per-shard batch size (3 shards = 96 global)")
        run.add_argument("--lr", type=float, default=1e-5, help="DMD2 learning rate for student and fake-score")
        run.add_argument("--fake-ratio", type=int, default=5, help="Fake-score updates per student step (DMD2 TTUR)")
        run.add_argument("--critic-warmup", type=int, default=50, help="Critic-only updates before generator step 1")
        run.add_argument("--ema-decay", type=float, default=0.995, help="Student parameter EMA decay")
        run.add_argument("--paired-weight", type=float, default=0.0, help="Optional paired ODE weight (0 = pure DMD2)")
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--teacher", type=Path, default=CHECKPOINTS / "augment" / "teacher.pt")
        run.add_argument("--aux", type=Path, default=AUX, help="Frozen aux probe checkpoint used only for validation metrics")
        run.add_argument("--data", type=Path, default=DATA)
        run.add_argument("--resume", action="store_true")
    compare = modes.add_parser("compare", help="Score the fixed held-out H8 validation windows")
    compare.add_argument("checkpoint", type=Path)
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("--data", type=Path, default=DATA)
    compare.add_argument("--physics", type=Path, default=PHYSICS)
    compare.add_argument("--vae", type=Path, help="Wan2.1 VAE weights")
    compare.add_argument("--panel", type=Path, default=LABELS / "student_validation_windows.json")
    compare.add_argument("--nfe", type=int, default=8)
    compare.add_argument("--student", type=Path)
    compare.add_argument("--visual-quality", action="store_true")
    compare.add_argument("--baselines", action="store_true", help="Also score copying and true-latent reconstruction")
    args = cli.parse_args()
    if args.mode == "compare":
        from .validation import compare_student
        if args.nfe <= 0 or (args.baselines and not args.visual_quality):
            cli.error("--nfe must be positive, and --baselines requires --visual-quality")
        compare_student(args)
    else:
        if args.select > args.until:
            cli.error("--select must be reached by --until")
        if args.fake_ratio < 1:
            cli.error("--fake-ratio must be at least 1")
        distill(args)


if __name__ == "__main__":
    main()
