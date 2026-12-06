from pathlib import Path
import numpy as np
import torch


class Replay:
    def __init__(self, directory):
        root = Path(directory)
        self.frames = np.load(root / "frames.npy")  # sequential read; all gathers below address RAM
        if self.frames.dtype != np.float16 or self.frames.shape[1:] != (16,28,28):
            raise ValueError("frames.npy must be fp16 single-image Wan latents")
        with np.load(root / "rows.npz") as f:
            for k in ("obs","nxt","actions","episode","tick","terminal","truncated","split","coverage","coverage_kind"):
                setattr(self, k, f[k])
        n = len(self.obs)
        if self.actions.shape != (n,2) or not np.isfinite(self.actions).all() or np.abs(self.actions).max() > 1.00001:
            raise ValueError("Expected finite normalized relative32 actions")
        if any(v.shape != (n,) for v in (self.nxt,self.episode,self.tick,self.terminal,self.truncated,self.split)):
            raise ValueError("Transition arrays disagree")
        if min(self.obs.min(),self.nxt.min()) < 0 or max(self.obs.max(),self.nxt.max()) >= len(self.frames):
            raise ValueError("Frame index out of range")
        if self.coverage.shape != (len(self.frames),) or self.coverage_kind.shape != self.coverage.shape:
            raise ValueError("Coverage must be frame-aligned")
        exact = self.coverage[self.coverage_kind == 1]
        if not np.isfinite(exact).all() or (exact < 0).any() or (exact > 1).any() or not np.isin(self.coverage_kind,[0,1,2]).all():
            raise ValueError("Invalid coverage labels")
        # Sort for links only. Training and evaluation retain the supplied row IDs.
        order = np.lexsort((self.tick, self.episode))
        a, b = order[:-1], order[1:]
        same = self.episode[a] == self.episode[b]
        if ((self.split[a] != self.split[b]) & same).any() or ((self.tick[a] == self.tick[b]) & same).any():
            raise ValueError("Episode leakage or duplicate episode/tick")
        link = same & (self.tick[a]+1 == self.tick[b]) & (self.nxt[a] == self.obs[b]) & ~self.terminal[a].astype(bool) & ~self.truncated[a].astype(bool)
        successor = np.full(n+1, n, dtype=np.int64)
        successor[a[link]] = b[link]
        i = np.arange(n)
        self.chains = np.column_stack([i, successor[i], successor[successor[i]], successor[successor[successor[i]]]])
        self.single, self.four, self.labeled = {}, {}, {}
        owner = np.full(len(self.frames), -1, dtype=np.int8)
        for s in (0,1,2):
            self.single[s] = idx = np.flatnonzero(self.split == s)
            self.four[s] = idx[self.chains[idx,-1] < n]
            frames = np.unique(np.concatenate([self.obs[idx], self.nxt[idx]]))
            if (owner[frames] >= 0).any():
                raise ValueError("Frame IDs shared across splits")
            owner[frames] = s
            self.labeled[s] = frames[self.coverage_kind[frames] > 0]

        labeled = self.labeled[0]
        self.positive_ids = labeled[self.coverage_kind[labeled] == 2]
        self.hard_ids = labeled[(self.coverage_kind[labeled] == 1) & (self.coverage[labeled] >= .90)]

    def images(self, ids, device):
        return torch.from_numpy(self.frames[ids]).to(device=device,dtype=torch.float32)

    def batch(self, ids, horizon, device):
        rows = self.chains[ids,:horizon]
        return (self.images(self.obs[ids], device), self.images(self.nxt[rows[:,-1]], device),
                torch.from_numpy(self.actions[rows]).to(device=device, dtype=torch.float32))

    def labels(self, ids, device):
        return (self.images(ids, device), torch.as_tensor(self.coverage[ids], device=device),
                torch.as_tensor(self.coverage_kind[ids], device=device))
