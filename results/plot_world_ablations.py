"""Plot SF-DMD and SGF+ world-model distillation ablations from archived CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"

INK = "#1c1917"
MUTED = "#57534e"
LIGHT_GRID = "#e7e5e4"
CRIMSON = "#dc2626"
BLUE = "#2563eb"
SLATE = "#475569"
TEAL = "#0f766e"
GREEN = "#15803d"
PLUM = "#7e3af2"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def plot_world_sgf_plus() -> None:
    rows = {r["key"]: r for r in _read_csv("world_distill_ablations.csv")}
    conf = _read_csv("world_gradient_conflict.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.edgecolor": "#a8a29e",
            "axes.linewidth": 0.8,
        }
    )

    fig = plt.figure(figsize=(14.4, 7.6), facecolor="white", dpi=180)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.24)

    horizons = [8, 16, 32, 48, 64]
    specs = [
        ("clean_dmd2_s500", "TF DMD2 (1-NFE)", CRIMSON, ":o", 1.8),
        ("fm_teacher_8nfe", "FM Teacher (8-NFE)", BLUE, "--d", 2.0),
        ("A0_sf_frozen_ctx_s750", "Bi SF-DMD · frozen ctx (s750)", SLATE, "-o", 2.1),
        ("A3_sgf_plus_s750", "Bi SGF+ · decoupled (s750)", TEAL, "-s", 2.2),
        ("A3_sgf_plus_s1000", "Bi SGF+ · decoupled (s1000)", GREEN, "-^", 2.3),
    ]

    # (a) 64-step T-block survival (/64)
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(32, 66, color="#f5f5f4", zorder=0)
    ax.axvline(32, color="#a8a29e", ls="--", lw=0.9, zorder=1)
    for key, label, col, mk, lw in specs:
        ys = [int(rows[key][f"r64_vis_s{h}"]) for h in horizons]
        ax.plot(horizons, ys, mk, color=col, lw=lw, ms=4.8, label=label, zorder=3)
    ax.text(32.8, 12, "extrapolation (>32)", fontsize=7.8, color=MUTED)
    for key, col, dy in (
        ("A3_sgf_plus_s1000", GREEN, 2.0),
        ("A0_sf_frozen_ctx_s750", SLATE, -4.5),
        ("fm_teacher_8nfe", BLUE, -1.0),
        ("clean_dmd2_s500", CRIMSON, -1.0),
    ):
        v = int(rows[key]["r64_vis_s64"])
        ax.text(65.0, v + dy, f"{v}/64", fontsize=8.0, fontweight="bold", color=col, va="center")
    ax.set_xticks(horizons)
    ax.set_xlim(6, 72)
    ax.set_ylim(8, 68)
    ax.set_xlabel("Open-loop rollout step (trained up to 32)", color=INK)
    ax.set_ylabel("Intact single-component T-blocks (/64)", color=INK)
    ax.set_title("(a) Structural survival across 64-step extrapolation", loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=7)
    ax.grid(axis="y", color=LIGHT_GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    # (b) 64-step T-block Mask IoU
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(32, 66, color="#f5f5f4", zorder=0)
    ax.axvline(32, color="#a8a29e", ls="--", lw=0.9, zorder=1)
    for key, label, col, mk, lw in specs:
        ys = [float(rows[key][f"r64_iou_s{h}"]) for h in horizons]
        ax.plot(horizons, ys, mk, color=col, lw=lw, ms=4.8, label=label, zorder=3)
    for key, col, dy in (
        ("A0_sf_frozen_ctx_s750", SLATE, 0.014),
        ("A3_sgf_plus_s1000", GREEN, -0.022),
        ("fm_teacher_8nfe", BLUE, 0.0),
        ("clean_dmd2_s500", CRIMSON, 0.0),
    ):
        v = float(rows[key]["r64_iou_s64"])
        ax.text(65.0, v + dy, f"{v:.3f}", fontsize=8.0, fontweight="bold", color=col, va="center")
    ax.set_xticks(horizons)
    ax.set_xlim(6, 72)
    ax.set_ylim(0.12, 0.84)
    ax.set_xlabel("Open-loop rollout step", color=INK)
    ax.set_ylabel("T-block mask IoU vs. simulator", color=INK)
    ax.set_title("(b) Shape & pose overlap across 64 steps (Mask IoU)", loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=7)
    ax.grid(axis="y", color=LIGHT_GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    # (c) 64-step T-block center error (px)
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(32, 66, color="#f5f5f4", zorder=0)
    ax.axvline(32, color="#a8a29e", ls="--", lw=0.9, zorder=1)
    for key, label, col, mk, lw in specs:
        ys = [float(rows[key][f"r64_tpx_s{h}"]) for h in horizons]
        ax.plot(horizons, ys, mk, color=col, lw=lw, ms=4.8, label=label, zorder=3)
    for key, col, dy in (
        ("clean_dmd2_s500", CRIMSON, 0.0),
        ("fm_teacher_8nfe", BLUE, 0.0),
        ("A3_sgf_plus_s1000", GREEN, 0.8),
        ("A0_sf_frozen_ctx_s750", SLATE, -1.0),
    ):
        v = float(rows[key]["r64_tpx_s64"])
        ax.text(65.0, v + dy, f"{v:.1f} px", fontsize=8.0, fontweight="bold", color=col, va="center")
    ax.set_xticks(horizons)
    ax.set_xlim(6, 73)
    ax.set_ylim(0, 33)
    ax.set_xlabel("Open-loop rollout step", color=INK)
    ax.set_ylabel("T-block center error (px, lower is better)", color=INK)
    ax.set_title("(c) T-block center localization error (px)", loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=7)
    ax.grid(axis="y", color=LIGHT_GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    # (d) Role-gradient conflict angle (deg)
    ax = fig.add_subplot(gs[1, 1])
    ax.axhline(90.0, color="#78716c", ls=":", lw=1.1, label="90° conflict threshold")
    for mtag, lbl, c_a, c_f, ls in (
        ("sgf_plus", "SGF+", CRIMSON, PLUM, "-"),
        ("sf_frozen_ctx", "Frozen-ctx SF", "#ef4444", "#a855f7", "--"),
    ):
        pts = sorted((int(r["step"]), float(r["attn_angle_deg"]), float(r["ffn_angle_deg"])) for r in conf if r["method"] == mtag)
        st = [p[0] for p in pts]
        ad = [p[1] for p in pts]
        fd = [p[2] for p in pts]
        ax.plot(st, ad, ls, marker="o", color=c_a, lw=1.9, ms=4.5, label=f"{lbl} Attention (mean {np.mean(ad):.1f}°)")
        ax.plot(st, fd, ls, marker="s", color=c_f, lw=1.9, ms=4.5, label=f"{lbl} FFN (mean {np.mean(fd):.1f}°)")
    ax.set_ylim(78, 118)
    ax.set_xlabel("Distillation step", color=INK)
    ax.set_ylabel("Angle between context & denoiser grads (deg)", color=INK)
    ax.set_title("(d) Role-gradient conflict on PushT DiT", loc="left", fontsize=10.0, fontweight="bold", color=INK, pad=7)
    ax.grid(axis="y", color=LIGHT_GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    DOCS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOCS / "world_sgf_plus.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_world_sgf_plus()
