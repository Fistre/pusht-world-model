"""Fit inverse dynamics and frame coverage on the archived transitions."""
import argparse
import json
import math
import os
import time
from pathlib import Path

from world.paths import DATA

import numpy as np
import torch
from torch.nn import functional as F

from world.data import Replay
from world.model import Coverage, IDM


def frozen(m):
    return m.requires_grad_(False).eval()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def corrupt(x):
    t = torch.rand(len(x), device=x.device) * .96 + .02
    eps = torch.randn_like(x)
    return t, torch.lerp(x, eps, t[:, None,None,None]), eps-x


def train_aux(idm, coverage, batch, labels):
    z, nxt, a = batch
    frames, target, kind = labels
    pred = coverage(frames)
    exact = kind == 1
    # A censored terminal observation says only that its coverage exceeds .95.
    ref = torch.where(exact, target, .95)
    residual = torch.where(exact, ref-pred, F.relu(ref-pred))
    # The sign of (coverage-.95) is known even when its magnitude was censored.
    threshold_logits = (pred.float() - .95) / .01
    crossing = F.binary_cross_entropy_with_logits(threshold_logits, (~exact).float())
    return F.smooth_l1_loss(idm(z,nxt), a[:,0], beta=.1) + residual.square().mean() + .005*crossing


def coverage_batch(rng, replay, count, device):
    all_ids = replay.labeled[0]
    rare = count // 8 if len(replay.positive_ids) and len(replay.hard_ids) else 0
    parts = [rng.choice(all_ids, count - 2*rare)]
    if rare:
        parts.extend([rng.choice(replay.positive_ids, rare), rng.choice(replay.hard_ids, rare)])
    return replay.labels(np.concatenate(parts), device)


def action_loss(idm, z, real, pred, a):
    with torch.no_grad():
        # Dynamics can alias saturated or blocked controls. Downweight controls
        # the frozen inverse model cannot recover from the genuine transition.
        real_error = (idm(z,real)-a[:,0]).abs().mean(1)
        motion = (real-z).square().mean((1,2,3))
        weight = torch.exp(-real_error/.25) * (motion > 1e-7)
    per = F.smooth_l1_loss(idm(z,pred), a[:,0], beta=.1, reduction="none").mean(1)
    return (weight*per).mean()


@torch.no_grad()
def metrics(args, replay, models):
    rng = np.random.default_rng(args.seed+125)
    s = args.eval_split
    device = args.device
    out = {"split":s}
    idm = models["idm"]
    for h in ([1] if args.stage == "aux" else [1,4]):
        ids = rng.permutation(replay.single[s] if h==1 else replay.four[s])[:args.eval_rows]
        if not len(ids):
            raise ValueError(f"Empty evaluation horizon {h}")
        sums = {}
        def add(key, x):
            sums[key] = sums.get(key, 0.) + x.float().sum().item()
        shuffled = np.roll(ids,1)
        for start in range(0,len(ids),args.batch):
            sl = slice(start,start+args.batch)
            z, target, a = replay.batch(ids[sl], h, device)
            def mse(x,y):
                return (x-y).square().flatten(1).mean(1)
            add("copy_mse", mse(z,target))
            if h==1:
                add("idm_real_mae",(idm(z,target)-a[:,0]).abs().mean(1))
                add("idm_copy_mae",(idm(z,z)-a[:,0]).abs().mean(1))
            if args.stage == "aux":
                continue
            alt = torch.as_tensor(replay.actions[replay.chains[shuffled[sl],:h]],device=device,dtype=a.dtype)
            teacher = models["teacher"]
            kv,_ = teacher.context(z)
            noise = torch.randn_like(z)
            t, noisy, vt = corrupt(target)
            add("fm_velocity_mse",mse(teacher.velocity(kv,noisy,t,a),vt))
            noises = [noise] + [torch.randn_like(noise) for _ in range(h-1)] if args.stage=="dmd" else []
            for tag, control in (("correct",a),("shuffled",alt)):
                if args.stage == "teacher":
                    x = noise
                    for j in range(args.nfe):
                        t_eval = x.new_full((len(x),),1-j/args.nfe)
                        x = x - teacher.velocity(kv,x,t_eval,control)/args.nfe
                else:
                    x = z
                    for j in range(h):
                        step_kv = kv if j==0 else teacher.context(x)[0]
                        x = models["student"].generate(step_kv,control[:,j],noises[j])
                add(tag+"_mse", mse(x,target))
                if h==1:
                    add(tag+"_idm_mae_against_true_action",(idm(z,x)-a[:,0]).abs().mean(1))
        out[f"h{h}"] = {"n":len(ids),**{k:v/len(ids) for k,v in sums.items()}}
    # Include every rare near-threshold/censored label despite subsampling ordinary rows.
    ids = replay.labeled[s]
    exact = replay.coverage_kind[ids] == 1
    near = exact & (replay.coverage[ids] >= .90)
    selected = np.unique(np.concatenate([rng.permutation(ids)[:args.eval_rows],ids[near | ~exact]]))
    fp = neg = cens = hits = nexact = 0
    err = 0.
    for batch_ids in np.array_split(selected,max(1,math.ceil(len(selected)/args.batch))):
        if len(batch_ids)==0:
            continue
        z,y,k = replay.labels(batch_ids,device)
        p = models["coverage"](z)
        e = k==1
        hard_neg = e & (y>=.90) & (y<=.95)
        neg += hard_neg.sum().item()
        fp += (hard_neg & (p>.95)).sum().item()
        cens += (k==2).sum().item()
        hits += ((k==2) & (p>.95)).sum().item()
        err += (p[e]-y[e]).abs().sum().item()
        nexact += e.sum().item()
    out["coverage"] = dict(exact_n=nexact,exact_mae=err/nexact if nexact else None,
                           near_negative_n=neg,near_false_positive=fp,censored_terminal_n=cens,
                           censored_pred_gt95=hits)
    return out


def aux_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=4271)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-rows", type=int, default=256)
    args = parser.parse_args(argv)
    args.stage = "aux"
    args.eval_split = 1
    if min(args.batch, args.save_every, args.eval_rows, args.epochs) <= 0 or (
        args.steps is not None and args.steps <= 0
    ):
        parser.error("Budgets and batch must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume is None and (args.out / "latest.pt").exists():
        raise FileExistsError("Choose a fresh output directory or supply --resume")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    replay = Replay(args.data)
    rows = replay.single[0]
    if not len(rows) or not len(replay.labeled[0]):
        raise ValueError("Empty auxiliary training pool")
    models = dict(idm=IDM().to(args.device), coverage=Coverage().to(args.device))
    # Keep the parameter order in the original AdamW checkpoint.
    params = list(models["idm"].parameters()) + list(models["coverage"].parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    step = 0
    if args.resume:
        saved = load(args.resume)
        for key in ("stage", "data", "batch", "seed", "lr"):
            if config[key] != saved["config"][key]:
                raise ValueError(f"Resume changed {key}")
        for key, model in models.items():
            model.load_state_dict(saved[key])
        opt.load_state_dict(saved["optimizer"])
        step = saved["step"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)

    spe = math.ceil(len(rows) / args.batch)
    stop = args.steps or spe * args.epochs
    use_cuda = args.device.startswith("cuda")
    devices = []
    if use_cuda:
        index = torch.device(args.device).index
        devices = [torch.cuda.current_device() if index is None else index]
    first = step
    began = time.monotonic()
    while step < stop:
        epoch, slot = divmod(step, spe)
        if slot == 0 or step == first:
            order = np.random.default_rng(args.seed + epoch).permutation(rows)
        ids = order[slot * args.batch:(slot + 1) * args.batch]
        batch = replay.batch(ids, 1, args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            labels = coverage_batch(rng, replay, len(ids), args.device)
            loss = train_aux(models["idm"], models["coverage"], batch, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step == 1 or step % 50 == 0 or step == stop:
            print(json.dumps(dict(step=step, loss=loss.detach().item(), grad_norm=norm.item(),
                                  elapsed=time.monotonic() - began)), flush=True)
        if step % args.save_every == 0 or step == stop:
            with torch.random.fork_rng(devices=devices), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                torch.random.default_generator.manual_seed(args.seed + 95)
                if use_cuda:
                    with torch.cuda.device(devices[0]):
                        torch.cuda.manual_seed(args.seed + 95)
                val = metrics(args, replay, models)
            with (args.out / "metrics.jsonl").open("a") as log:
                print(json.dumps(dict(stage=args.stage, step=step, **val), allow_nan=False), file=log)
            weights = {key: model.state_dict() for key, model in models.items()}
            state = dict(**weights, model=weights["coverage"], optimizer=opt.state_dict(), step=step,
                         numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(args.device) if use_cuda else None,
                         config=config, init_record=None, torch_version=str(torch.__version__))
            pending = args.out / "latest.tmp"
            torch.save(state, pending)
            latest = args.out / "latest.pt"
            pending.replace(latest)
            if step == stop:
                os.link(latest, args.out / "aux.pt")


def main():
    import sys

    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        parser = argparse.ArgumentParser(description="Train the PushT auxiliary model or flow-matching teacher.")
        parser.add_argument("stage", choices=("aux", "teacher"))
        parser.print_help()
        return
    stage, *options = sys.argv[1:]
    if stage == "aux":
        aux_main(options)
    elif stage == "teacher":
        from world.distributed import train_teacher
        train_teacher(options)
    else:
        raise SystemExit(f"Unknown training stage: {stage}. Choose aux or teacher.")


if __name__ == "__main__":
    main()
