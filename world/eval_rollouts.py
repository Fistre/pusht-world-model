"""Unified evaluator for Clean-Frame Encoder Drift, H8 Validation, 32-Step Rollout, and 64-Step Extrapolation.

Supports all world-model families in this repository via `--spec NAME=KIND:PATH`:
  - `teacher8`: multi-step causal Flow-Matching teacher (`selected_fm.pt`, 8 Euler steps in `[0.02, 0.98]`)
  - `legacy_student`: 1-step student (`TF-DMD2`, `TF-dCM`, or frozen-encoder `SF-DMD`) paired with frozen FM context
  - `sgf_suite`: exported `SGF+` / `SF-DMD` / `Anchored SGF+` checkpoint containing `student` and optional `context`
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import numpy as np
import torch

from agent.model import AgentTeacher
from agent.rgb_metrics import locate, measure, noises, read_recorded_rgb, t_geometry
from data.codec import FrameCodec
import standard_env
from .anchored_sfdmd import compute_clean_encoder_anchor_loss
from .distill import TEACHER_T_MAX
from .distributed import ResidentReplay
from .model import ImageDynamics
from .sfdmd import denoise_nfe
from .train import frozen
from .validation import NOISE_SEED, panel

CHECK32 = (0, 4, 8, 16, 32)
CHECK64 = (0, 8, 16, 32, 48, 64)
DEFAULT_TRAJ_CSV = Path(__file__).resolve().parents[1] / "results" / "world_model_trajectories.csv"


def load_world_model_pair(
    kind: str,
    ck_path: Path,
    frozen_fm_teacher: ImageDynamics,
    device: str = "cuda",
) -> tuple[ImageDynamics, ImageDynamics, str, int]:
    """Return `(ctx_net, den_net, roll_kind, nfe)` for `teacher8`, `legacy_student`, or `sgf_suite`."""
    raw_ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if kind == "teacher8":
        net = ImageDynamics().to(device).eval()
        net.load_state_dict(raw_ck["model"])
        return net, net, "teacher8", 8
    if kind == "legacy_student":
        net = ImageDynamics().to(device).eval()
        net.load_state_dict(raw_ck["student"] if "student" in raw_ck else raw_ck["model"])
        return frozen_fm_teacher, net, "legacy_student", 1
    if kind == "sgf_suite":
        den = ImageDynamics().to(device).eval()
        den.load_state_dict(raw_ck["student"])
        nfe = int(raw_ck.get("nfe", 1))
        mode = str(raw_ck.get("mode", "sgf_plus"))
        if raw_ck.get("context") is not None:
            if mode in ("sf_shared_detach", "sgf_shared_grad"):
                ctx = den
            else:
                ctx = ImageDynamics().to(device).eval()
                ctx.load_state_dict(raw_ck["context"])
        else:
            ctx = frozen_fm_teacher
        return ctx, den, "sgf_suite", nfe
    raise ValueError(f"Unknown checkpoint kind: {kind}")


def step_model_once(
    ctx_net: ImageDynamics,
    den_net: ImageDynamics,
    roll_kind: str,
    nfe: int,
    z: torch.Tensor,
    action: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    kv, _ = ctx_net.context(z)
    if roll_kind == "legacy_student":
        return den_net.generate(kv, action, noise)
    if roll_kind == "sgf_suite":
        return denoise_nfe(den_net, kv, action, noise, nfe=nfe, t_max=TEACHER_T_MAX)
    if roll_kind == "teacher8":
        cur = noise.clone()
        dt = 1.0 / 8.0
        for k_step in range(8):
            tv = max(0.02, min(0.98, 1.0 - k_step / 8.0))
            cur = cur - den_net.velocity(kv, cur, cur.new_full((len(cur),), tv), action) * dt
        return cur
    raise ValueError(f"Unexpected roll_kind={roll_kind}")


def load_windows32(raw_data_dir: Path, traj_csv: Path = DEFAULT_TRAJ_CSV) -> list[dict]:
    """Load the canonical 32-window split-2 test panel and replay ground-truth simulator RGB/coverage."""
    by_win: dict[int, list[dict]] = {}
    with traj_csv.open() as f:
        for r in csv.DictReader(f):
            by_win.setdefault(int(r["window"]), []).append(r)

    windows = []
    env = standard_env.StandardEnv()
    try:
        with np.load(raw_data_dir / "rows.npz", allow_pickle=False) as replay:
            seeds = replay["seed"]
            episodes = replay["episode"]
            ticks = replay["tick"]
            splits = replay["split"]
            obs = replay["obs"]
            nxt = replay["nxt"]
            acts = replay["actions"]

            for w in sorted(by_win):
                rows_w = sorted(by_win[w], key=lambda x: int(x["step"]))
                r0 = rows_w[0]
                seed = int(r0["reset_seed"])
                tick0 = int(r0["episode_tick"])
                gallery = int(r0["gallery"])
                csv_acts = np.array(
                    [[float(rows_w[s]["relative32_x"]), float(rows_w[s]["relative32_y"])] for s in range(1, 33)],
                    dtype=np.float32,
                )
                cands = np.flatnonzero((seeds == seed) & (ticks == tick0) & (splits == 2))
                matched = [
                    int(c)
                    for c in cands
                    if c + 32 <= len(seeds)
                    and np.all(seeds[c : c + 32] == seed)
                    and np.all(ticks[c : c + 32] == tick0 + np.arange(32))
                    and np.all(splits[c : c + 32] == 2)
                    and np.array_equal(nxt[c : c + 31], obs[c + 1 : c + 32])
                    and np.allclose(acts[c : c + 32], csv_acts, atol=1e-6)
                ]
                assert len(matched) == 1
                root = matched[0]
                prefix = root - tick0 + np.arange(tick0 + 32)
                assert np.all(episodes[prefix] == int(episodes[root]))

                sim_cov = np.array([float(rows_w[s]["simulator_coverage_pct"]) for s in range(33)], dtype=np.float64)
                frame, info = env.reset(seed)
                window_rgb = {}
                replayed_cov = []
                if tick0 == 0:
                    window_rgb[0] = frame.copy()
                    replayed_cov.append(100.0 * info["coverage"])
                for t_idx, a in enumerate(acts[prefix], start=1):
                    frame, _, _, _, info = env.step(a)
                    w_step = t_idx - tick0
                    if 0 <= w_step <= 32:
                        replayed_cov.append(100.0 * info["coverage"])
                        if w_step in CHECK32:
                            window_rgb[w_step] = frame.copy()
                assert np.allclose(np.array(replayed_cov, dtype=np.float64), sim_cov, atol=1e-6)

                path = root + np.arange(32)
                windows.append(
                    dict(
                        window=w,
                        gallery=gallery,
                        seed=seed,
                        tick0=tick0,
                        root=root,
                        frame_ids=np.r_[obs[root], nxt[path]],
                        actions=acts[path].astype(np.float32),
                        sim_cov=sim_cov,
                        rgb=window_rgb,
                    )
                )
    finally:
        env.close()
    return windows


def load_windows64(
    raw_data_dir: Path,
    traj_csv: Path = DEFAULT_TRAJ_CSV,
    target_n: int = 64,
) -> list[dict]:
    """Construct the deterministic 64-window `split == 2` 64-step extrapolation panel."""
    by_win: dict[int, list[dict]] = {}
    with traj_csv.open() as f:
        for r in csv.DictReader(f):
            by_win.setdefault(int(r["window"]), []).append(r)

    with np.load(raw_data_dir / "rows.npz", allow_pickle=False) as replay:
        seeds = replay["seed"]
        episodes = replay["episode"]
        ticks = replay["tick"]
        splits = replay["split"]
        obs = replay["obs"]
        nxt = replay["nxt"]
        acts = replay["actions"]
        terminal = replay["terminal"].astype(bool)
        truncated = replay["truncated"].astype(bool)

    def is_valid_64(c: int) -> bool:
        if c + 64 > len(seeds):
            return False
        ep = episodes[c]
        t0 = ticks[c]
        return bool(
            np.all(splits[c : c + 64] == 2)
            & np.all(episodes[c : c + 64] == ep)
            & np.all(ticks[c : c + 64] == t0 + np.arange(64))
            & np.array_equal(nxt[c : c + 63], obs[c + 1 : c + 64])
            & (~np.any(terminal[c : c + 63]))
            & (~np.any(truncated[c : c + 63]))
        )

    chosen_roots: list[tuple[int, str]] = []
    used_episodes: set[int] = set()
    for w in sorted(by_win):
        r0 = sorted(by_win[w], key=lambda x: int(x["step"]))[0]
        cands = np.flatnonzero((seeds == int(r0["reset_seed"])) & (ticks == int(r0["episode_tick"])) & (splits == 2))
        for c in cands:
            if is_valid_64(int(c)):
                chosen_roots.append((int(c), f"orig_w{w}"))
                used_episodes.add(int(episodes[c]))
                break

    rng = np.random.default_rng(2026120664)
    for ep in np.unique(episodes[np.flatnonzero(splits == 2)]):
        if len(chosen_roots) >= target_n:
            break
        if int(ep) in used_episodes:
            continue
        ep_rows = np.flatnonzero((episodes == ep) & (splits == 2))
        ep_rows = ep_rows[np.argsort(ticks[ep_rows])]
        valid_c = [int(r) for r in ep_rows if is_valid_64(int(r))]
        if not valid_c:
            continue
        pick_c = valid_c[int(rng.integers(0, max(1, len(valid_c) // 2)))]
        chosen_roots.append((pick_c, f"ext_ep{int(ep)}"))
        used_episodes.add(int(ep))

    windows = []
    env = standard_env.StandardEnv()
    try:
        for idx_w, (root, tag) in enumerate(chosen_roots):
            seed = int(seeds[root])
            tick0 = int(ticks[root])
            prefix = root - tick0 + np.arange(tick0 + 64)
            frame, info = env.reset(seed)
            window_rgb = {}
            replayed_cov = []
            if tick0 == 0:
                window_rgb[0] = frame.copy()
                replayed_cov.append(100.0 * info["coverage"])
            for t_idx, a in enumerate(acts[prefix], start=1):
                frame, _, _, _, info = env.step(a)
                w_step = t_idx - tick0
                if 0 <= w_step <= 64:
                    replayed_cov.append(100.0 * info["coverage"])
                    if w_step in CHECK64:
                        window_rgb[w_step] = frame.copy()
            path = root + np.arange(64)
            windows.append(
                dict(
                    win_idx=idx_w,
                    tag=tag,
                    seed=seed,
                    tick0=tick0,
                    root=root,
                    frame_ids=np.r_[obs[root], nxt[path]],
                    actions=acts[path].astype(np.float32),
                    sim_cov=np.array(replayed_cov, dtype=np.float64),
                    rgb=window_rgb,
                )
            )
    finally:
        env.close()
    return windows


@torch.no_grad()
def evaluate_clean_encoder_drift(
    specs: dict[str, tuple[str, Path]],
    frozen_fm_teacher: ImageDynamics,
    data_view: Path,
    device: str = "cuda:0",
) -> dict[str, dict[str, float]]:
    replay = ResidentReplay(data_view, device, resident=False)
    val_ids = replay.single[1][:256]
    z0, z1, a0 = replay.batch(val_ids, 1, device)
    out = {}
    for name, (kind, ck_path) in specs.items():
        ctx_net, den_net, _, _ = load_world_model_pair(kind, ck_path, frozen_fm_teacher, device=device)
        torch.manual_seed(20261206)
        kv_mse = float(compute_clean_encoder_anchor_loss("kv_norm", ctx_net, frozen_fm_teacher, z0, z1, a0, device).item())
        torch.manual_seed(20261206)
        func_mse = float(compute_clean_encoder_anchor_loss("func_fm", ctx_net, frozen_fm_teacher, z0, z1, a0, device).item())
        torch.manual_seed(20261206)
        gt_mse = float(compute_clean_encoder_anchor_loss("gt_fm", ctx_net, frozen_fm_teacher, z0, z1, a0, device).item())
        out[name] = dict(kv_norm_mse=kv_mse, func_fm_mse=func_mse, gt_fm_mse=gt_mse)
        del ctx_net, den_net
    return out


@torch.inference_mode()
def evaluate_h8_panel(
    specs: dict[str, tuple[str, Path]],
    agent_teacher: AgentTeacher,
    cov_head: torch.nn.Module,
    codec: FrameCodec,
    data_dir: Path,
    physics_path: Path,
    panel_path: Path,
) -> dict[str, dict]:
    roots, _, ids, actions, _, _ = panel("validation", "quick", panel_path, data_dir)
    with np.load(physics_path) as p:
        idx = np.searchsorted(p["frame_id"], ids)
        truth = p["coverage"][idx]
        rid = np.searchsorted(p["row_id"], roots[:, None] + np.arange(8))
        moved = (p["motion_px"][rid] >= 1.0).any(1)

    frames = np.load(data_dir / "frames.npy", mmap_mode="r")
    raw8 = read_recorded_rgb(data_dir, ids[:, -1])
    geom8 = [(locate(im), t_geometry(im)) for im in raw8]

    out = {}
    for name, (kind, ck_path) in specs.items():
        ctx_net, den_net, roll_kind, nfe = load_world_model_pair(kind, ck_path, agent_teacher)
        imagined_cls, rgb_m8, mse8_list = [], [], []
        for i in range(0, len(roots), 16):
            sl = slice(i, i + 16)
            ctrl = torch.as_tensor(actions[sl], device="cuda")
            z = torch.as_tensor(frames[ids[sl, 0]], device="cuda").float()
            target8 = torch.as_tensor(frames[ids[sl, -1]], device="cuda").float()
            preds = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for j in range(8):
                    noise = noises(NOISE_SEED, roots[sl], j, "cuda")
                    z = step_model_once(ctx_net, den_net, roll_kind, nfe, z, ctrl[:, j], noise)
                    preds.append(agent_teacher.agent_state(z))
            imagined_cls.extend(cov_head(torch.stack(preds, 1).float()).float().sigmoid().squeeze(-1).cpu().tolist())
            mse8_list.extend((z.float() - target8).square().flatten(1).mean(1).cpu().tolist())
            dec8 = codec.decode_rgb(z)
            rgb_m8.extend(measure(gt, im, True) for gt, im in zip(geom8[sl], dec8, strict=True))

        imagine = np.asarray(imagined_cls)
        t_deg = [m["t_angle_deg"] for m in rgb_m8 if m["t_angle_deg"] is not None]
        t_px = [m["t_center_px"] for m in rgb_m8 if m["t_center_px"] is not None]
        p_px = [m["pusher_center_px"] for m in rgb_m8 if m["pusher_center_px"] is not None]
        t_full = sum(1 for m in rgb_m8 if m["t_pred_status"] == "full")
        out[name] = dict(
            windows=int(len(roots)),
            nfe=nfe,
            h8_cov_mae_pp=float(100.0 * np.abs(imagine[:, -1] - truth[:, -1]).mean()),
            h1_cov_mae_pp=float(100.0 * np.abs(imagine[:, 0] - truth[:, 1]).mean()),
            moving_h8_cov_mae_pp=float(100.0 * np.abs(imagine[moved, -1] - truth[moved, -1]).mean()),
            h8_latent_mse=float(np.mean(mse8_list)),
            vis_t_full=int(t_full),
            t_paired_n=int(len(t_deg)),
            t_angle_deg=float(np.mean(t_deg)) if t_deg else None,
            t_center_px=float(np.mean(t_px)) if t_px else None,
            pusher_px=float(np.mean(p_px)) if p_px else None,
        )
        del ctx_net, den_net
    return out


def _summarize_step_rgb(real_geom, real_rgb, dec_s):
    m_list = [measure(gt, im, True) for gt, im in zip(real_geom, dec_s, strict=True)]
    t_px = [m["t_center_px"] for m in m_list if m["t_center_px"] is not None]
    t_deg = [m["t_angle_deg"] for m in m_list if m["t_angle_deg"] is not None]
    t_iou = [m["t_mask_iou"] for m in m_list if m["t_mask_iou"] is not None]
    p_px = [m["pusher_center_px"] for m in m_list if m["pusher_center_px"] is not None]
    lap_sharp = [float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for im in dec_s]
    sim_sharp = [float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for im in real_rgb]
    return m_list, dict(
        t_visible_full=int(sum(1 for m in m_list if m["t_pred_status"] == "full")),
        t_real_full=int(sum(1 for m in m_list if m["t_real_status"] == "full")),
        t_paired_n=int(len(t_px)),
        t_center_px_mean=float(np.mean(t_px)) if t_px else None,
        t_angle_deg_mean=float(np.mean(t_deg)) if t_deg else None,
        t_mask_iou_mean=float(np.mean(t_iou)) if t_iou else None,
        pusher_center_px_mean=float(np.mean(p_px)) if p_px else None,
        laplacian_sharpness=float(np.mean(lap_sharp)),
        sim_laplacian_sharpness=float(np.mean(sim_sharp)),
        sharpness_ratio=float(np.mean(lap_sharp) / max(1e-8, np.mean(sim_sharp))),
        status_counts={
            st: int(sum(1 for m in m_list if m["t_pred_status"] == st))
            for st in ("full", "clipped", "multiple", "missing")
        },
    )


@torch.inference_mode()
def evaluate_open_loop_rollout(
    specs: dict[str, tuple[str, Path]],
    agent_teacher: AgentTeacher,
    cov_head: torch.nn.Module,
    codec: FrameCodec,
    raw_data_dir: Path,
    horizon: int = 32,
    traj_csv: Path = DEFAULT_TRAJ_CSV,
) -> dict[str, dict]:
    check_steps = CHECK32 if horizon == 32 else CHECK64
    windows = load_windows32(raw_data_dir, traj_csv) if horizon == 32 else load_windows64(raw_data_dir, traj_csv)
    frames_mmap = np.load(raw_data_dir / "frames.npy", mmap_mode="r")
    frame_id_grid = np.stack([w["frame_ids"] for w in windows], axis=0)
    z0 = torch.from_numpy(np.array(frames_mmap[frame_id_grid[:, 0]], dtype=np.float32)).cuda()
    z_true_all = torch.from_numpy(np.array(frames_mmap[frame_id_grid], dtype=np.float32)).cuda()
    ctrl = torch.from_numpy(np.stack([w["actions"] for w in windows], axis=0)).cuda()
    sim_cov = np.stack([w["sim_cov"] for w in windows], axis=0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        cls0 = 100.0 * cov_head(agent_teacher.agent_state(z0).float()).float().sigmoid().squeeze(-1).cpu().numpy()

    starts = [w["root"] for w in windows]
    noise_bank = torch.stack([noises(72337, starts, j, "cuda") for j in range(horizon)], dim=1)
    real_rgb_by_step = {s: np.stack([w["rgb"][s] for w in windows], axis=0) for s in check_steps}
    real_geom_by_step = {s: [(locate(im), t_geometry(im)) for im in real_rgb_by_step[s]] for s in check_steps}

    out = {}
    for name, (kind, ck_path) in specs.items():
        ctx_net, den_net, roll_kind, nfe = load_world_model_pair(kind, ck_path, agent_teacher)
        z = z0.clone()
        cls_preds = [cls0.copy()]
        latents_at_check = {0: z0.clone()}
        mse_by_step = []

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(horizon):
                z = step_model_once(ctx_net, den_net, roll_kind, nfe, z, ctrl[:, j], noise_bank[:, j])
                step_idx = j + 1
                cls_preds.append(100.0 * cov_head(agent_teacher.agent_state(z).float()).float().sigmoid().squeeze(-1).cpu().numpy())
                mse_by_step.append(float((z.float() - z_true_all[:, step_idx].float()).square().mean().item()))
                if step_idx in check_steps:
                    latents_at_check[step_idx] = z.clone()

        cls_preds_arr = np.stack(cls_preds, axis=1)
        per_step_mae = np.abs(cls_preds_arr[:, 1:] - sim_cov[:, 1:]).mean(axis=0)
        geom_summary = {}
        for s in check_steps[1:]:
            dec_s = codec.decode_rgb(latents_at_check[s])
            _, geom_summary[str(s)] = _summarize_step_rgb(real_geom_by_step[s], real_rgb_by_step[s], dec_s)

        out[name] = dict(
            nfe=nfe,
            windows=len(windows),
            horizon=horizon,
            pooled_mae_pp=float(per_step_mae.mean()),
            final_mae_pp=float(per_step_mae[-1]),
            final_latent_mse=float(mse_by_step[-1]),
            per_step_mae_pp=[float(x) for x in per_step_mae],
            per_step_latent_mse=mse_by_step,
            geometry=geom_summary,
        )
        del ctx_net, den_net
    return out


def _parse_specs(items: list[str]) -> dict[str, tuple[str, Path]]:
    specs: dict[str, tuple[str, Path]] = {}
    for item in items:
        name, rest = item.split("=", 1)
        kind, path_str = rest.split(":", 1)
        specs[name] = (kind, Path(path_str))
    return specs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", action="append", required=True, help="Checkpoint spec `NAME=KIND:PATH`")
    p.add_argument("--raw-data", type=Path, required=True, help="Raw PushT dataset directory with `rows.npz` & `frames.npy`")
    p.add_argument("--data-view", type=Path, help="ResidentReplay view directory (enables clean-encoder drift & H8)")
    p.add_argument("--agent-ckpt", type=Path, required=True, help="Path to `selected_agent.pt`")
    p.add_argument("--vae", type=Path, required=True, help="Path to `Wan2.1_VAE.pth`")
    p.add_argument("--physics", type=Path, help="Path to `heldout_physics.npz` for H8 evaluation")
    p.add_argument("--panel", type=Path, help="Path to `student_validation_windows.json` for H8 evaluation")
    p.add_argument("--traj-csv", type=Path, default=DEFAULT_TRAJ_CSV)
    p.add_argument("--horizons", type=int, nargs="+", default=[32, 64], choices=[32, 64])
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    t0 = time.monotonic()
    torch.set_float32_matmul_precision("high")
    specs = _parse_specs(args.spec)

    ck_agent = torch.load(args.agent_ckpt, map_location="cpu", weights_only=True)
    agent_teacher = frozen(AgentTeacher()).cuda()
    agent_teacher.load_state_dict(ck_agent["teacher"])
    cov_head = frozen(torch.nn.Linear(512, 1)).cuda()
    cov_head.load_state_dict(ck_agent["coverage"])
    codec = FrameCodec(device="cuda:0", weight=args.vae)

    payload: dict[str, object] = {}
    if args.data_view is not None:
        payload["clean_encoder_drift"] = evaluate_clean_encoder_drift(specs, agent_teacher, args.data_view, "cuda:0")
    if args.data_view is not None and args.physics is not None and args.panel is not None:
        payload["h8_validation"] = evaluate_h8_panel(
            specs, agent_teacher, cov_head, codec, args.data_view, args.physics, args.panel
        )
    for h in args.horizons:
        payload[f"rollout{h}_blind"] = evaluate_open_loop_rollout(
            specs, agent_teacher, cov_head, codec, args.raw_data, horizon=h, traj_csv=args.traj_csv
        )
    payload["elapsed_s"] = time.monotonic() - t0

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved evaluation summary to {args.out_json} in {payload['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
