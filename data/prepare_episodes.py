"""Build the PushT replay index from one or more ordered offline RGB exports."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import DATA, LABELS
from .encode_frames import open_rgb
from .targets import rank


HORIZON = 300
SPLIT_NAMES = ("train", "validation", "blind")
LABEL_FILES = tuple(f"archived_peak_ranks{suffix}.npz" for suffix in ("", "_validation", "_blind"))


def fold(seed):
    """Assign all trajectories with the same reset seed to the same split."""
    digest = hashlib.blake2b(f"pusht-offline-v1/{seed}".encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 10
    return 0 if bucket < 8 else bucket - 7


def read_json(path):
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return spec


def read_export(path, spec):
    episodes = spec.get("episodes")
    if (spec.get("action_protocol") != "relative32_v1" or not isinstance(episodes, list) or not episodes
            or not all(isinstance(spec.get(k), str) and spec[k] for k in ("rgb", "labels"))):
        raise ValueError(f"{path}: expected relative32_v1, RGB and label paths, and a nonempty episodes list")
    for i, ep in enumerate(episodes):
        if not isinstance(ep, dict):
            raise ValueError(f"{path} episode {i}: expected a JSON object")
        seed, steps, terminal = ep.get("seed"), ep.get("steps"), ep.get("terminal")
        if type(seed) is not int or not 0 <= seed <= np.iinfo(np.int64).max:
            raise ValueError(f"{path} episode {i}: invalid numeric reset seed")
        if type(steps) is not int or not 1 <= steps <= HORIZON:
            raise ValueError(f"{path} episode {i}: expected 1 to {HORIZON} actions")
        if type(terminal) is not bool or type(ep.get("bc", False)) is not bool:
            raise ValueError(f"{path} episode {i}: terminal and bc must be booleans")
        flags = {"truncated": steps == HORIZON, "collection_cut": not terminal and steps < HORIZON}
        for key, expected in flags.items():
            if ep.get(key, expected) is not expected:
                raise ValueError(f"{path} episode {i}: {key} conflicts with length or success")

    n = sum(ep["steps"] for ep in episodes)
    count = n + len(episodes)
    rgb_path = (path.parent / spec["rgb"]).resolve()
    open_rgb(rgb_path, count)
    labels_path = path.parent / spec["labels"]
    with np.load(labels_path, allow_pickle=False) as labels:
        actions, coverage = labels["actions"], labels["coverage"]
        kind = labels["coverage_kind"] if "coverage_kind" in labels else None
    if (actions.shape != (n, 2) or actions.dtype.kind not in "fiu"
            or not np.isfinite(actions).all() or ((actions < -1) | (actions > 1)).any()):
        raise ValueError(f"{labels_path}: expected {n} finite relative32 actions in [-1,1] with two components")
    if (coverage.shape != (count,) or coverage.dtype.kind not in "fiu"
            or np.isinf(coverage).any() or ((coverage < 0) | (coverage > 1)).any()):
        raise ValueError(f"{labels_path}: expected {count} frame coverage values in [0,1] or NaN")
    if kind is None:
        kind = np.isfinite(coverage).astype(np.uint8)
    elif kind.shape != (count,) or kind.dtype.kind not in "iu" or not np.isin(kind, (0, 1, 2)).all():
        raise ValueError(f"{labels_path}: expected a frame-aligned integer coverage_kind vector of 0, 1 or 2")
    if not np.isfinite(coverage[kind == 1]).all():
        raise ValueError(f"{labels_path}: exact coverage labels require finite values")
    if ((kind == 2) & (coverage < .95)).any():
        raise ValueError(f"{labels_path}: a censor bound must be at least .95 or NaN")

    start = 0
    for i, ep in enumerate(episodes):
        stop = start + ep["steps"] + 1
        arrivals = slice(start + 1, stop)
        values, types = coverage[arrivals], kind[arrivals]
        above = (types == 2) | ((types == 1) & (values > .95))
        success = ep["terminal"]
        known_last = types[-1] != 0
        if above[:-1].any() or (known_last and bool(above[-1]) != success):
            raise ValueError(f"{path} episode {i}: arrival coverage conflicts with strict post-step success")
        if success:
            kind[stop - 1] = 2
        if kind[start] == 1 and coverage[start] > .95:
            kind[start] = 2
        start = stop

    coverage = coverage.astype(np.float32)
    coverage[kind == 0] = np.nan
    coverage[kind == 2] = .95
    return rgb_path, episodes, actions.astype(np.float32), coverage, kind.astype(np.uint8)


def demonstration_ids(episodes, config):
    if config is None:
        return {i for i, ep in enumerate(episodes) if ep.get("bc", False)}
    if not isinstance(config, dict) or config.keys() - {"step_budget", "seed"}:
        raise ValueError("demonstrations must contain optional step_budget and seed fields")
    budgets = config.get("step_budget")
    rng_seed = config.get("seed", 26012031)
    if type(rng_seed) is not int or rng_seed < 0:
        raise ValueError("demonstrations.seed must be a nonnegative integer")
    if budgets is not None and (
        not isinstance(budgets, dict) or budgets.keys() != set(SPLIT_NAMES)
        or any(type(n) is not int or n < 0 for n in budgets.values())
    ):
        raise ValueError("demonstrations.step_budget must give nonnegative integers for train, validation and blind")
    fastest = {}
    for i, ep in enumerate(episodes):
        if ep["terminal"]:
            previous = fastest.get(ep["seed"])
            if previous is None or ep["steps"] < episodes[previous]["steps"]:
                fastest[ep["seed"]] = i
    if budgets is None:
        return set(fastest.values())
    rng = np.random.default_rng(rng_seed)
    selected = set()
    for split, name in enumerate(SPLIT_NAMES):
        pool = [i for seed, i in fastest.items() if fold(seed) == split]
        total = 0
        for i in rng.permutation(pool):
            if total >= budgets[name]:
                break
            selected.add(i)
            total += episodes[i]["steps"]
    return selected


def write_peak_ranks(rows, coverage, kind, directory):
    """Propagate causal reset and post-step coverage bounds within each episode."""
    lo = np.zeros(len(kind), dtype=np.uint8)
    hi = np.full(len(kind), 5, dtype=np.uint8)
    exact = kind == 1
    lo[exact] = hi[exact] = rank(coverage[exact])
    lo[kind == 2] = hi[kind == 2] = 5
    directory.mkdir(parents=True, exist_ok=True)
    for split, filename in enumerate(LABEL_FILES):
        ids = np.flatnonzero(rows["split"] == split)
        starts = np.flatnonzero(rows["tick"][ids] == 0)
        resets = rows["obs"][ids[starts]]
        arrivals = rows["nxt"][ids]
        peak_lo = lo[arrivals].copy()
        peak_hi = hi[arrivals].copy()
        nonterminal = ~rows["terminal"][ids]
        peak_hi[nonterminal] = np.minimum(peak_hi[nonterminal], 4)
        ends = np.r_[starts[1:], len(ids)] if len(starts) else starts
        for reset, left, right in zip(resets, starts, ends, strict=True):
            peak_lo[left:right] = np.maximum.accumulate(np.maximum(peak_lo[left:right], lo[reset]))
            peak_hi[left:right] = np.maximum.accumulate(np.maximum(peak_hi[left:right], hi[reset]))
        with (directory / filename).open("xb") as archive:
            np.savez_compressed(archive, reset_frame=resets, reset_coverage=coverage[resets],
                                reset_lo=lo[resets], reset_hi=hi[resets], row=ids,
                                peak_lo=peak_lo, peak_hi=peak_hi)


def prepare(manifest_path, out, labels_out=None):
    spec = read_json(manifest_path)
    if "sources" in spec:
        if spec.keys() & {"episodes", "rgb", "labels"}:
            raise ValueError("List sources in an aggregate manifest or describe one export directly")
        sources = spec["sources"]
        if (not isinstance(sources, list) or not 1 <= len(sources) <= 256
                or not all(isinstance(p, str) and p for p in sources)):
            raise ValueError("Expected between one and 256 source export manifest paths")
        paths = [(manifest_path.parent / p).resolve() for p in sources]
        if len(set(paths)) != len(paths):
            raise ValueError("Source export manifest paths must be distinct")
        exports = [read_export(path, read_json(path)) for path in paths]
    else:
        exports = [read_export(manifest_path, spec)]
    files, episodes_by_file, action_parts, coverage_parts, kind_parts = zip(*exports, strict=True)
    episodes = [ep for group in episodes_by_file for ep in group]
    demos = demonstration_ids(episodes, spec.get("demonstrations"))
    actions = np.concatenate(action_parts)
    coverage = np.concatenate(coverage_parts)
    kind = np.concatenate(kind_parts)
    n, frames = len(actions), len(coverage)

    rows = dict(obs=np.empty(n, np.int64), nxt=np.empty(n, np.int64), episode=np.empty(n, np.int32),
                tick=np.empty(n, np.int16), seed=np.empty(n, np.int64), source=np.empty(n, np.uint8),
                split=np.empty(n, np.uint8), bc=np.empty(n, np.bool_), terminal=np.zeros(n, np.bool_),
                truncated=np.zeros(n, np.bool_), collection_cut=np.zeros(n, np.bool_))
    frame_source = np.empty(frames, dtype=np.uint8)
    frame_ref = np.empty(frames, dtype=np.int64)
    episode = row_start = frame_start = 0
    for source, group in enumerate(episodes_by_file):
        file_frame_start = frame_start
        for ep in group:
            steps, seed, success = ep["steps"], ep["seed"], ep["terminal"]
            row_end, frame_end = row_start + steps, frame_start + steps + 1
            idx = slice(row_start, row_end)
            obs = np.arange(frame_start, frame_end - 1)
            rows["obs"][idx], rows["nxt"][idx] = obs, obs + 1
            rows["episode"][idx], rows["tick"][idx] = episode, np.arange(steps)
            rows["seed"][idx], rows["split"][idx] = seed, fold(seed)
            rows["source"][idx], rows["bc"][idx] = source, episode in demos
            rows["terminal"][row_end - 1] = success
            rows["truncated"][row_end - 1] = steps == HORIZON
            rows["collection_cut"][row_end - 1] = not success and steps < HORIZON
            episode += 1
            row_start, frame_start = row_end, frame_end
        frame_source[file_frame_start:frame_start] = source
        frame_ref[file_frame_start:frame_start] = np.arange(frame_start - file_frame_start)

    labels_out = labels_out or out
    for filename in LABEL_FILES:
        if (labels_out / filename).exists():
            raise FileExistsError(labels_out / filename)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "rows.npz", **rows, actions=actions, coverage=coverage, coverage_kind=kind)
    np.savez(out / "frame_locations.npz", source=frame_source, ref=frame_ref)
    paths = [os.path.relpath(file, out.resolve()) for file in files]
    (out / "sources.json").write_text(json.dumps({"files": paths}, indent=2) + "\n")
    stats = {"rows": n, "frames": frames, "episodes": len(episodes),
             "split_rows": dict(zip(SPLIT_NAMES, np.bincount(rows["split"], minlength=3).tolist(), strict=True)),
             "bc_rows": dict(zip(SPLIT_NAMES, np.bincount(rows["split"][rows["bc"]], minlength=3).tolist(), strict=True)),
             "coverage_kind": np.bincount(kind, minlength=3).tolist()}
    write_peak_ranks(rows, coverage, kind, labels_out)
    (out / "selection.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, type=Path, help="Export or multi-source JSON manifest")
    parser.add_argument("--out", default=DATA, type=Path, help="New replay index directory")
    parser.add_argument("--labels-out", default=LABELS, type=Path, help="Directory for peak-rank archives")
    args = parser.parse_args()
    print(json.dumps(prepare(args.episodes, args.out, args.labels_out), indent=2))


if __name__ == "__main__":
    main()
