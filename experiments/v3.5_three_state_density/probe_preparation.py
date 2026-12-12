#!/usr/bin/env python3
"""Measure independent disk-copy and common initramfs preparation costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import time


def io():
    return {k: int(v) for k, v in (line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
            if k in ("read_bytes", "write_bytes", "rchar", "wchar")}


def measure(label, fn):
    before = io()
    start = time.monotonic()
    result = fn()
    seconds = time.monotonic() - start
    print(json.dumps(dict(mode=label, seconds=seconds, **{k: v - before[k] for k, v in io().items()})))
    return result


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def cached_initrd(tree, cache):
    """Cache the common, immutable newc tree. Keep per-VM data outside it."""
    if tree.resolve() in (cache.resolve(), *cache.resolve().parents):
        raise ValueError("cache must be outside initramfs tree")
    files = sorted(tree.rglob("*"))
    key = hashlib.sha256(b"newc-v1")
    names = []
    for path in files:
        meta = path.lstat()
        name = str(path.relative_to(tree))
        names.append(os.fsencode(name))
        payload = None
        if stat.S_ISREG(meta.st_mode):
            payload = digest(path)
        elif stat.S_ISLNK(meta.st_mode):
            payload = os.readlink(path)
        elif not stat.S_ISDIR(meta.st_mode):
            raise ValueError(f"unsupported initrd entry {path}")
        key.update(json.dumps([name, meta.st_mode, meta.st_uid, meta.st_gid, meta.st_mtime_ns,
                               payload]).encode())
    target = cache / (key.hexdigest() + ".cpio")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=cache) as tmp:
            subprocess.run(["cpio", "--quiet", "-o", "-0", "-H", "newc"], cwd=tree,
                           input=b"\0".join(names) + b"\0", stdout=tmp, check=True)
            os.fsync(tmp.fileno())
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("initrd_tree", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_dir) as scratch:
        root = Path(scratch)
        dst = root / "disk"
        print(json.dumps(dict(filesystem=subprocess.check_output(
            ["stat", "-f", "-c", "%T", root], text=True).strip(), disk_bytes=args.source.stat().st_size)))
        for mode in ("never", "always"):
            def copy():
                subprocess.run(["cp", "--reflink=" + mode, "--sparse=auto", "--", args.source, dst], check=True)
                with dst.open("rb") as f:
                    os.fsync(f.fileno())
            measure("reflink_" + mode, copy)
            if digest(dst) != digest(args.source):
                raise RuntimeError("disk copy mismatch")
            dst.unlink()
        build = lambda: cached_initrd(args.initrd_tree, root)
        first = measure("initrd_build", build)
        second = measure("initrd_hit", build)
        if not first.samefile(second):
            raise RuntimeError("unexpected cache miss")


if __name__ == "__main__":
    main()
