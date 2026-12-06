"""Same-frame Dreamer 4 targets from the archived PushT transitions."""

import argparse
import json
from pathlib import Path

import numpy as np


from . import DATA


OFFSETS = 9
THRESHOLDS = (0.2, 0.4, 0.6, 0.8, 0.95)
# Integer tenths keep equality of the possible reward endpoints exact.
POINTS = np.array([0, 1, 2, 3, 4, 10], dtype=np.int16)


def rank(coverage):
    """Count claimed levels. The last threshold is strictly greater than 0.95."""
    return (sum((coverage >= t).astype(np.uint8) for t in THRESHOLDS[:-1])
            + (coverage > THRESHOLDS[-1]))


def archived_peak_ranks(path):
    """Read optional peak-rank bounds from an explicitly supplied archive."""
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as bounds:
        return dict(bounds)


class JointTargets:
    """Rows address obs by default and nxt with arrival=True. Both start at offset 0.

    A done target is an official termination or TimeLimit truncation at that
    frame. A storage cut ends linkage and does not change the environment flag.
    Reset thresholds are already claimed for free, as in agent/evaluate.py.
    """

    def __init__(self, rows, recovered=None):
        obs, nxt = (np.asarray(rows[k]) for k in ("obs", "nxt"))
        ep, tick, split = (np.asarray(rows[k]) for k in ("episode", "tick", "split"))
        terminal, truncated, cut = (np.asarray(rows[k], dtype=bool) for k in
                                    ("terminal", "truncated", "collection_cut"))
        bc = np.asarray(rows["bc"], dtype=bool)
        action = np.asarray(rows["actions"], dtype=np.float32)
        coverage, kind = (np.asarray(rows[k]) for k in ("coverage", "coverage_kind"))
        n = len(obs)
        if not n or action.shape != (n, 2) or any(
            v.shape != (n,) for v in (obs, nxt, ep, tick, split, terminal, truncated, cut, bc)
        ):
            raise ValueError("Expected aligned transition vectors and [N,2] relative32 actions")
        if not np.isfinite(action).all() or np.any(np.abs(action) > 1.00001):
            raise ValueError("Expected finite, normalized relative32 actions")
        if coverage.ndim != 1 or coverage.shape != kind.shape or not np.isin(kind, (0, 1, 2)).all():
            raise ValueError("Expected frame-aligned unknown/exact/right-censored coverage labels")
        if min(obs.min(), nxt.min(), tick.min()) < 0 or max(obs.max(), nxt.max()) >= len(kind):
            raise ValueError("Frame ID or episode tick out of range")
        exact = kind == 1
        if not np.isfinite(coverage[exact]).all() or ((coverage[exact] < 0) | (coverage[exact] > 1)).any():
            raise ValueError("Exact coverage must be finite and in [0,1]")

        order = np.lexsort((tick, ep, split))
        a, b = order[:-1], order[1:]
        same = (ep[a] == ep[b]) & (split[a] == split[b])
        if (same & (tick[a] == tick[b])).any():
            raise ValueError("Duplicate episode tick within a split")
        done = terminal | truncated
        linked = (same & (tick[b] == tick[a].astype(np.int64) + 1)
                  & (obs[b] == nxt[a]) & ~done[a] & ~cut[a])
        a, b = a[linked], b[linked]
        if (bc[a] != bc[b]).any():
            raise ValueError("Demonstration membership changed within an uninterrupted episode")
        successor = np.full(n + 1, n, dtype=np.int64)
        successor[a] = b
        predecessor = np.full(n, n, dtype=np.int64)
        predecessor[b] = a

        lo = np.zeros(len(kind), dtype=np.uint8)
        hi = np.full(len(kind), 5, dtype=np.uint8)
        lo[exact] = hi[exact] = rank(coverage[exact])
        lo[kind == 2] = hi[kind == 2] = 5
        next_lo, next_hi = lo[nxt].copy(), hi[nxt].copy()
        # The archived success flag also gives a bound where a scalar is absent.
        next_lo[terminal] = 5
        next_hi[~terminal] = np.minimum(next_hi[~terminal], 4)
        if (next_lo > next_hi).any():
            raise ValueError("Coverage conflicts with the archived strict post-step success flag")

        recovered_row = np.zeros(n, dtype=bool)
        peak_lo = np.empty(n, dtype=np.uint8)
        peak_hi = np.empty(n, dtype=np.uint8)
        if recovered is not None:
            ids = recovered["row"]
            roots = recovered["reset_frame"]
            rl, rh = recovered["reset_lo"], recovered["reset_hi"]
            pl, ph = recovered["peak_lo"], recovered["peak_hi"]
            if (not np.array_equal(ids, np.flatnonzero(split == 0))
                    or not np.array_equal(roots, obs[(split == 0) & (tick == 0)])
                    or roots.shape != rl.shape or rl.shape != rh.shape
                    or ids.shape != pl.shape or pl.shape != ph.shape
                    or ((rl < 0) | (rl > rh) | (rh > 5)).any()
                    or ((pl < 0) | (pl > ph) | (ph > 5)).any()
                    or (pl[terminal[ids]] != 5).any()):
                raise ValueError("Recovered peak ranks do not align with the offline training split")
            lo[roots], hi[roots] = rl, rh
            peak_lo[ids], peak_hi[ids] = pl, ph
            recovered_row[ids] = True

        after_reward = np.zeros(n + 1, dtype=np.float32)
        after_mask = np.zeros(n + 1, dtype=bool)
        # Bounds on the claimed peak after the preceding transition. A fragment
        # without full history can constrain its peak from below with its obs.
        # All possible rewards agree iff the two extreme increments agree.
        for i in order:
            prev = predecessor[i]
            if prev == n:
                lower, upper = lo[obs[i]], hi[obs[i]] if tick[i] == 0 else 5
            else:
                lower, upper = peak_lo[prev], peak_hi[prev]
            if recovered_row[i]:
                if peak_lo[i] < lower or peak_hi[i] < upper:
                    raise ValueError(f"Recovered peak bounds decreased at row {i}")
                arrival_lo, arrival_hi = peak_lo[i], peak_hi[i]
            else:
                arrival_lo, arrival_hi = next_lo[i], next_hi[i]
                peak_lo[i] = max(lower, next_lo[i])
                peak_hi[i] = max(upper, next_hi[i])
            minimum = max(0, int(POINTS[arrival_lo]) - int(POINTS[upper]))
            maximum = max(0, int(POINTS[arrival_hi]) - int(POINTS[lower]))
            if minimum == maximum:
                after_reward[i] = minimum / 10
                after_mask[i] = True

        self.n = n
        self._split, self._bc, self._terminal = split, bc, terminal
        self._action = np.concatenate((action, np.zeros((1, 2), dtype=np.float32)))
        self._action_mask = np.r_[bc, False]
        self._paths = np.empty((n + 1, OFFSETS), dtype=np.int64)
        self._paths[:, 0] = np.arange(n + 1)
        for t in range(1, OFFSETS):
            self._paths[:, t] = successor[self._paths[:, t - 1]]
        self._before = (
            np.r_[after_reward[predecessor], 0].astype(np.float32),
            np.r_[after_mask[predecessor] | (tick == 0), False],
            np.zeros(n + 1, dtype=np.float32),
            np.r_[np.ones(n, dtype=bool), False],
        )
        self._after = (
            after_reward, after_mask, np.r_[done, False].astype(np.float32),
            np.r_[np.ones(n, dtype=bool), False],
        )

    def get(self, ids, arrival=False):
        ids = np.asarray(ids)
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= self.n)):
            raise ValueError("Target row IDs must be a one-dimensional array of valid indices")
        paths = self._paths[ids.astype(np.int64, copy=False)]
        if arrival:
            action_rows = np.column_stack((paths[:, 1:], self._paths[paths[:, -1], 1]))
            labels = (values[paths] for values in self._after)
        else:
            action_rows = paths
            labels = (np.column_stack((before[paths[:, 0]], after[paths[:, :-1]]))
                      for before, after in zip(self._before, self._after, strict=True))
        reward, reward_mask, done, done_mask = labels
        action_mask = self._action_mask[action_rows]
        return dict(action=np.where(action_mask[..., None], self._action[action_rows], 0),
                    action_mask=action_mask, reward=reward, reward_mask=reward_mask,
                    done=done, done_mask=done_mask)

    def counts(self):
        """Counts by split, supervision group, sampling view and temporal offset."""
        counts = {}
        for split in np.unique(self._split):
            groups = counts[int(split)] = {}
            for demo, group in ((True, "demonstration"), (False, "non_demonstration")):
                ids = np.flatnonzero((self._split == split) & (self._bc == demo))
                views = groups[group] = {}
                for name, arrival, anchors in (("decision", False, ids), ("arrival", True, ids),
                                                ("terminal_arrival", True, ids[self._terminal[ids]])):
                    target = self.get(anchors, arrival)
                    views[name] = dict(
                        anchors=len(anchors), action=target["action_mask"].sum(axis=0).tolist(),
                        reward=target["reward_mask"].sum(axis=0).tolist(),
                        positive_reward=((target["reward"] > 0) & target["reward_mask"]).sum(axis=0).tolist(),
                        done=target["done_mask"].sum(axis=0).tolist(),
                        done_positive=((target["done"] == 1) & target["done_mask"]).sum(axis=0).tolist(),
                    )
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--peak-ranks", type=Path, help="Optional archived training peak bounds")
    parser.add_argument("--out", type=Path, help="Optional JSON destination for target counts")
    args = parser.parse_args()
    with np.load(args.data / "rows.npz", allow_pickle=False) as rows:
        targets = JointTargets(rows, recovered=archived_peak_ranks(args.peak_ranks))
    summary = dict(rows=str((args.data / "rows.npz").resolve()), offsets=list(range(OFFSETS)),
                   split_names={0: "train", 1: "validation", 2: "blind"}, counts=targets.counts())
    result = json.dumps(summary, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
