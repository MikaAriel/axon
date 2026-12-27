"""Record one packed FMA example per inner function in a non-stripped x86 build."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

path = Path(sys.argv[1])
listing = subprocess.check_output(["objdump", "-d", "-C", "-M", "intel", "--no-show-raw-insn", str(path)],
                                  text=True)
seen = {}
function = None
for line in listing.splitlines():
    if line.endswith(">:"):
        function = re.match(r"^[a-f0-9]+ <void \(anonymous namespace\)::(avx2_fma|avx512)::blocked<"
                            r"(float|double), ([468])ul>", line)
    if not function:
        continue
    isa, scalar, rows = function.groups()
    opcode = "ps" if scalar == "float" else "pd"
    reg = "ymm" if isa == "avx2_fma" else "zmm"
    match = re.search(r"vfmadd\d+" + opcode + r"\s+" + reg + r"\d+,.+", line)
    if match:
        seen.setdefault(f"{isa}/{scalar}/{rows}", " ".join(match.group().split()))
if len(seen) != 8:
    raise ValueError(seen)
print(json.dumps({"math_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "examples": seen}, indent=2))
