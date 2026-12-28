"""Verify the stored raw set and reproduce every CSV. Run inside an AXON checkout."""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
CHECKS = [
    ("verify_heterogeneous", "event", "event", "--comparisons"),
    ("verify_heterogeneous", "rows", "rows"),
    ("verify_heterogeneous", "rows", "comparison", "--comparisons"),
    ("verify_row_repeats", "repeats", "repeats"),
    ("verify_split_attention", "attention", "attention"),
    ("verify_llama_baseline", "llm", "llm"),
    ("verify_shard_peer", "peer", "peer"),
]


def main():
    captures = [p for sub in {r[1] for r in CHECKS} for p in (HERE / sub).iterdir()]
    captures.append(HERE / "environment.json")
    if any(not p.is_file() or p.is_symlink() for p in captures):
        raise ValueError("expected regular files")
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n"
                       for p in sorted(captures))
    if manifest != (HERE / "SHA256SUMS").read_text():
        raise ValueError("missing, extra or changed capture")
    for script, source, table, *extra in CHECKS:
        result = subprocess.check_output([sys.executable, "-B", TOOLS / (script + ".py"),
                                          HERE / source, *extra])
        if result != (HERE / (table + ".csv")).read_bytes():
            raise ValueError("table mismatch " + table)
        print(table, len(result.splitlines()) - 1)


if __name__ == "__main__":
    main()
