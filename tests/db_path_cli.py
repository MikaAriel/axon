"""Exercise the native producer and the separate offline verifier."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

runner = sys.argv[1]
here = Path(__file__).resolve().parent
pg = len(sys.argv) == 3
driver = "postgresql" if pg else "sqlite"


def check(ok):
    if not ok:
        raise RuntimeError("DB path CLI contract failed")


def replay(*args):
    prefix = ["bash", str(here / "db.sh")] if pg else []
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "path.jsonl"
        with output.open("wb") as stream:
            result = subprocess.run([*prefix, runner, "compare", "--driver", driver, *args], stdout=stream)
        if pg and result.returncode == 77:
            sys.exit(77)
        result.check_returncode()
        summaries = subprocess.check_output([sys.executable, "-I", "-B",
            str(here.parent / "python" / "axon_db_path.py"), "verify", str(output), "--paired"])
        return [json.loads(row) for row in summaries.splitlines()]


check(json.loads(subprocess.check_output([runner, "plan", "--rows", "8"]))["rows"] == 8)
for invalid in (["run", "--driver", "postgresql"], ["run", "--rows", "0"],
                ["run", "--driver", "real"], ["compare", "--baseline", "direct"],
                ["run", "--arrivals", "-1"]):
    check(subprocess.run([runner, *invalid], capture_output=True).returncode != 0)
rows = replay("--rows", "8", "--arrivals", "9", "--deadline-us", "500000",
              "--period-us", "20000", "--slots", "9", "--baseline", "keys", "--route", "delta",
              "--background-us", "40000")
check(len(rows)==2 and all(r["delivered"]==9 and r["background_offered"]==5 for r in rows))
if not pg:
    rows = replay("--rows", "8", "--arrivals", "9", "--burst", "8", "--slots", "1",
                  "--deadline-us", "500000", "--baseline", "range")
    check(all(r["misses"]>=7 and r["states"]["busy"]>=7 for r in rows))
