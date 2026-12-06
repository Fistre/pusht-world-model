"""Independently Wan-encode the seven nonidentity RGB views of the training split."""

import argparse
from pathlib import Path
import time

import numpy as np

from . import DATA
from .codec import FrameCodec, LATENT_SHAPE
from .encode_frames import FrameSources, atomic_output, check_file, read_locations


def transform(rgb, group):
    rotated = np.rot90(rgb, group % 4, axes=(1, 2))
    return np.ascontiguousarray(rotated[:, :, ::-1] if group >= 4 else rotated)


def prepare(data, work, groups, codec, batch_frames, source_root=None):
    with np.load(data / "rows.npz", allow_pickle=False) as rows:
        train = rows["split"] == 0
        ids = np.union1d(rows["obs"][train], rows["nxt"][train])
    if not len(ids):
        raise ValueError("D4 views require at least one training frame")
    source, refs, files = read_locations(data, source_root)
    src, ref = source[ids], refs[ids]
    work.mkdir(parents=True, exist_ok=True)
    id_path = work / "train_frame_ids.npy"
    try:
        with atomic_output(id_path) as (stream, _):
            np.save(stream, ids, allow_pickle=False)
    except FileExistsError:
        if not np.array_equal(np.load(id_path, allow_pickle=False), ids):
            raise ValueError("The work directory already indexes different training frames")

    rgb_source = FrameSources(files, src, ref)
    for group in groups:
        path = work / f"view_{group}.npy"
        if path.exists():
            raise FileExistsError(path)
        started = time.monotonic()
        with atomic_output(path) as (_, temp):
            output = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16,
                                               shape=(len(ids), *LATENT_SHAPE))
            for start in range(0, len(ids), batch_frames):
                stop = min(start + batch_frames, len(ids))
                rgb = rgb_source.get(src[start:stop], ref[start:stop])
                z = codec.encode_rgb(transform(rgb, group)).cpu().numpy()
                if not np.isfinite(z).all():
                    raise ValueError(f"Nonfinite D4 group {group} at training frame position {start}")
                output[start:stop] = z
            output.flush()
            del output
            check_file(temp, len(ids))
        print(f"group={group} frames={len(ids)} seconds={time.monotonic() - started:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, help="Base for relative RGB paths, default --data")
    parser.add_argument("--vae", type=Path, help="Wan2.1_VAE.pth, or use WAN_VAE_WEIGHTS")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--group", type=int, choices=range(1, 8), help="Encode a single group; default all seven")
    parser.add_argument("--batch-frames", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch_frames < 1:
        parser.error("--batch-frames must be positive")
    codec = FrameCodec(device=args.device, micro_batch=args.micro_batch, weight=args.vae)
    groups = [args.group] if args.group else range(1, 8)
    prepare(args.data, args.work_dir, groups, codec, args.batch_frames, args.source_root)


if __name__ == "__main__":
    main()
