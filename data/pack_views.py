"""Pack and verify the eight D4 cache files as a single tar or tar.zst archive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import numpy as np

from . import ARTIFACTS
from .encode_frames import atomic_output, check_file


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_tar(stream, work, members):
    with tarfile.open(fileobj=stream, mode="w|", dereference=True) as archive:
        for name in members:
            archive.add(work / name, arcname=name, recursive=False)


def read_tar(stream, expected):
    seen = {}
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError(f"Unexpected archive member: {member.name}")
            with archive.extractfile(member) as data:
                # Streaming TarFile member handles lack readinto.
                sha = hashlib.sha256()
                for block in iter(lambda: data.read(1024**2), b""):
                    sha.update(block)
                seen[member.name] = sha.hexdigest()
    if seen != expected:
        raise IOError("D4 archive payload differs from the encoded views")


def pack(work, destination):
    if destination.exists():
        raise FileExistsError(destination)
    ids = np.load(work / "train_frame_ids.npy", allow_pickle=False)
    if ids.ndim != 1 or ids.dtype != np.int64 or not len(ids) or (np.diff(ids) <= 0).any() or ids[0] < 0:
        raise ValueError("Expected sorted, unique, nonnegative int64 training frame IDs")
    members = {"train_frame_ids.npy": digest(work / "train_frame_ids.npy")}
    for group in range(1, 8):
        path = work / f"view_{group}.npy"
        check_file(path, len(ids))
        members[path.name] = digest(path)

    compressed = destination.name.endswith(".tar.zst")
    if not compressed and destination.suffix != ".tar":
        raise ValueError("Archive name must end in .tar or .tar.zst")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=work) as local:
        if compressed:
            with subprocess.Popen(["zstd", "-q", "-1", "-c"], stdin=subprocess.PIPE, stdout=local) as proc:
                with proc.stdin:
                    write_tar(proc.stdin, work, members)
                if proc.wait():
                    raise IOError("D4 archive compression failed")
            with subprocess.Popen(["zstd", "-qd", "-c", local.name], stdout=subprocess.PIPE) as proc:
                read_tar(proc.stdout, members)
                while proc.stdout.read(1024**2):
                    pass
                if proc.wait():
                    raise IOError("D4 archive decompression failed")
        else:
            write_tar(local, work, members)
            local.flush()
            local.seek(0)
            read_tar(local, members)
        local_path = Path(local.name)
        checksum = digest(local_path)
        with atomic_output(destination) as (output, temp):
            with local_path.open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024**2)
            output.flush()
            if digest(temp) != checksum:
                raise IOError("Published D4 archive differs from the verified local archive")
    return dict(archive=destination.name, sha256=checksum, bytes=destination.stat().st_size, members=members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "train_views.tar.zst")
    args = parser.parse_args()
    print(json.dumps(pack(args.work_dir, args.out), indent=2))


if __name__ == "__main__":
    main()
