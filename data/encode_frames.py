"""Encode indexed official PushT RGB frames into ordered, resumable NPY shards."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from . import DATA
from .codec import FrameCodec, IMAGE_SHAPE, LATENT_SHAPE, weight_path


DTYPE = np.dtype(np.float16)


def open_rgb(path, count=None):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if (not isinstance(frames, np.memmap) or frames.dtype != np.uint8 or frames.ndim != 4
            or frames.shape[1:] != IMAGE_SHAPE or not len(frames)
            or path.stat().st_size != frames.offset + frames.nbytes
            or (count is not None and len(frames) != count)):
        raise ValueError(f"{path}: expected one uint8 RGB NPY array with shape [F,224,224,3]")
    return frames


def read_locations(data, source_root=None):
    with np.load(data / "frame_locations.npz", allow_pickle=False) as loc:
        source, ref = loc["source"], loc["ref"]
    entries = json.loads((data / "sources.json").read_text())["files"]
    if not isinstance(entries, list) or not entries or not all(isinstance(p, str) and p for p in entries):
        raise ValueError("sources.json files must be a nonempty list of RGB NPY paths")
    if (source.ndim != 1 or source.shape != ref.shape or source.dtype != np.uint8
            or ref.dtype != np.int64 or not len(ref) or ref.min() < 0 or source.max() >= len(entries)):
        raise ValueError("Expected aligned uint8 source IDs and nonnegative int64 frame references")
    base = source_root or data
    return source, ref, [(base / path).resolve() for path in entries]


def load_index(data, shard_frames, weight=None, source_root=None):
    source, ref, files = read_locations(data, source_root)
    h = hashlib.sha256()
    h.update(source.tobytes())
    h.update(ref.astype("<i8", copy=False).tobytes())
    h.update(json.dumps([len(ref), list(map(str, files)), shard_frames, str(weight_path(weight)),
                         "wan21-singleframe-bf16-fp16-v1"]).encode())
    return source, ref, files, data / f"frames_parts-{h.hexdigest()[:16]}"


class FrameSources:
    """Memory-map each indexed RGB file once and read batches in frame order."""

    def __init__(self, files, source, ref):
        self.arrays = {}
        for source_id in np.unique(source):
            path = files[source_id]
            frames = open_rgb(path)
            if ref[source == source_id].max() >= len(frames):
                raise ValueError(f"RGB frame index is out of range in {path}")
            self.arrays[source_id] = frames

    def get(self, source, ref):
        images = np.empty((len(ref), *IMAGE_SHAPE), dtype=np.uint8)
        for source_id in np.unique(source):
            positions = np.flatnonzero(source == source_id)
            images[positions] = self.arrays[source_id][ref[positions]]
        return images


def check_file(path, count):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if (arr.shape != (count, *LATENT_SHAPE) or arr.dtype != DTYPE or not arr.flags.c_contiguous
            or path.stat().st_size != arr.offset + arr.nbytes):
        raise ValueError(f"invalid latent NPY header or length at {path}")
    return arr


@contextmanager
def atomic_output(path):
    f = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            yield f, tmp
        # Publish without replacing a valid shard or another manifest's merged result.
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def encode(a, source, ref, files, shards):
    first = a.part * len(shards) // a.parts
    last = (a.part + 1) * len(shards) // a.parts
    pending = []
    for start, stop, path in shards[first:last]:
        if path.is_file():
            check_file(path, stop - start)
        else:
            pending.append((start, stop, path))
    print(f"part={a.part}/{a.parts} shards={last - first} pending={len(pending)}", flush=True)
    if not pending:
        return

    indexes = np.concatenate([np.arange(start, stop) for start, stop, _ in pending])
    rgb = FrameSources(files, source[indexes], ref[indexes])
    codec = FrameCodec(device=a.device, micro_batch=a.micro_batch, weight=a.vae)
    for start, stop, path in pending:
        t0 = time.perf_counter()
        out = np.empty((stop - start, *LATENT_SHAPE), dtype=DTYPE)
        for i in range(start, stop, a.batch_frames):
            end = min(i + a.batch_frames, stop)
            pixels = rgb.get(source[i:end], ref[i:end])
            z = codec.encode_rgb(pixels).cpu().numpy()
            if not np.isfinite(z).all():
                raise ValueError(f"nonfinite WanVAE output in frame rows {i}:{end}")
            out[i - start:end - start] = z
        with atomic_output(path) as (f, tmp):
            np.save(f, out, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
            check_file(tmp, stop - start)
        elapsed = time.perf_counter() - t0
        print(f"frames={start}:{stop} sec={elapsed:.3f} fps={(stop - start) / elapsed:.2f} shard={path}",
              flush=True)


def merge(path, count, shards):
    if path.exists():
        raise FileExistsError(f"merged destination already exists: {path}")
    for start, stop, shard in shards:
        check_file(shard, stop - start)

    t0 = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as (f, tmp):
        np.lib.format.write_array_header_2_0(
            f, {"descr": DTYPE.str, "fortran_order": False, "shape": (count, *LATENT_SHAPE)}
        )
        for start, stop, shard in shards:
            z = np.load(shard, allow_pickle=False)
            if not np.isfinite(z).all():
                raise ValueError(f"nonfinite latent in {shard}")
            z.tofile(f)
        f.flush()
        os.fsync(f.fileno())
        joined = check_file(tmp, count)
        for start, stop, shard in shards:
            sample = check_file(shard, stop - start)
            if not (np.array_equal(joined[start], sample[0]) and np.array_equal(joined[stop - 1], sample[-1])):
                raise ValueError(f"merge readback mismatch in rows {start}:{stop}")
    print(f"merged={path} frames={count} sec={time.perf_counter() - t0:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--device", default="cuda")
    p.add_argument("--vae", type=Path, help="Wan2.1_VAE.pth, or use WAN_VAE_WEIGHTS")
    p.add_argument("--source-root", type=Path, help="Base for relative RGB paths, default DATA_DIR")
    p.add_argument("--part", type=int, default=0, help="zero-based worker index")
    p.add_argument("--parts", type=int, default=1, help="total number of workers")
    p.add_argument("--shard-frames", type=int, default=8192)
    p.add_argument("--batch-frames", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--merge", action="store_true", help="join all completed shards without loading the VAE")
    p.add_argument("--output", type=Path, help="merged NPY path, by default DATA_DIR/frames.npy")
    a = p.parse_args()
    if (min(a.shard_frames, a.batch_frames, a.micro_batch, a.parts) < 1 or not 0 <= a.part < a.parts
            or (a.output is not None and not a.merge)):
        p.error("sizes must be positive, 0 <= part < parts, and --output requires --merge")
    source, ref, files, folder = load_index(a.data_dir, a.shard_frames, a.vae, a.source_root)
    shards = []
    for start in range(0, len(ref), a.shard_frames):
        stop = min(start + a.shard_frames, len(ref))
        shards.append((start, stop, folder / f"frames-{start:09d}-{stop:09d}.npy"))
    print(f"indexed_frames={len(ref)} shards={len(shards)} folder={folder}", flush=True)
    if a.merge:
        merge(a.output or a.data_dir / "frames.npy", len(ref), shards)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        encode(a, source, ref, files, shards)


if __name__ == "__main__":
    main()
