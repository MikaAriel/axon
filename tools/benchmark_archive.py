#!/usr/bin/env python3
"""Build a separate, reproducible evidence ZIP without changing the benchmark tree."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "MANIFEST.json"
SCHEMA = "axon.benchmark-archive.v1"


def sources(root, untracked=False):
    flags = ["--cached"]
    if untracked:
        flags += ["--others", "--exclude-standard"]
    names = subprocess.check_output(
        ["git", "ls-files", "-z", *flags, "--", "benchmarks/"], cwd=root)
    return sorted(n.decode() for n in names.split(b"\0") if n)


def validate_names(names):
    if not names or sorted(set(names)) != names:
        raise ValueError("missing, unsorted or duplicate benchmark files")
    for name in names:
        path = PurePosixPath(name)
        if (not name.startswith("benchmarks/") or ".." in path.parts or str(path) != name
                or "\\" in name or ":" in name):
            raise ValueError(f"invalid benchmark path {name!r}")


def local(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"expected a regular file at {name}")
    return path


def digest(source, sink=None):
    h = hashlib.sha256()
    size = 0
    while chunk := source.read(1024 * 1024):
        if sink is not None:
            sink.write(chunk)
        h.update(chunk)
        size += len(chunk)
    return {"bytes": size, "sha256": h.hexdigest()}


def info(name, executable=False):
    entry = zipfile.ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    return entry


def manifest(files):
    return (json.dumps({"schema": SCHEMA, "files": files}, sort_keys=True, indent=2) + "\n").encode()


def pack(dest, root, names):
    validate_names(names)
    if dest.resolve().is_relative_to(root / "benchmarks"):
        raise ValueError("choose an output outside benchmarks/")
    files = {}
    with dest.open("xb") as output:
        try:
            with zipfile.ZipFile(output, "w") as archive:
                for name in names:
                    path = local(root, name)
                    entry = info(name, path.stat().st_mode & 0o111)
                    with path.open("rb") as src, archive.open(entry, "w") as dst:
                        files[name] = digest(src, dst)
                archive.writestr(info(MANIFEST), manifest(files))
        except BaseException:
            dest.unlink(missing_ok=True)
            raise


def verify(path, root=None, names=None):
    files = {}
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
        if not entries or entries.pop() != MANIFEST:
            raise ValueError("missing manifest")
        validate_names(entries)
        if names is not None and names != entries:
            raise ValueError("benchmark file list differs from checkout")
        for name in [*entries, MANIFEST]:
            if not stat.S_ISREG(archive.getinfo(name).external_attr >> 16):
                raise ValueError(f"expected regular archive member {name}")
        for name in entries:
            with archive.open(name) as src:
                files[name] = digest(src)
            if root is not None:
                with local(root, name).open("rb") as src:
                    if files[name] != digest(src):
                        raise ValueError(f"source changed at {name}")
        expected = manifest(files)
        if archive.getinfo(MANIFEST).file_size != len(expected) or archive.read(MANIFEST) != expected:
            raise ValueError("benchmark manifest mismatch")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "verify"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--include-untracked", action="store_true",
                        help="also read non-ignored files under benchmarks/ before their first commit")
    parser.add_argument("--compare", action="store_true", help="verify the complete local file set and contents")
    args = parser.parse_args()
    compare = args.compare or args.command == "pack"
    names = sources(ROOT, args.include_untracked) if compare else None
    if args.command == "pack":
        pack(args.archive, ROOT, names)
    count = verify(args.archive, ROOT if compare else None, names)
    with args.archive.open("rb") as stream:
        print(count, "files", digest(stream)["sha256"], args.archive.name)


if __name__ == "__main__":
    main()
