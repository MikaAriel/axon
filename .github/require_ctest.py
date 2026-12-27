"""A required feature must have run, even if CTest accepts a skip."""
import sys
from xml.etree import ElementTree

if len(sys.argv) < 3:
    raise SystemExit("usage: require_ctest.py report.xml test [test ...]")
passed = {
    case.get("name")
    for case in ElementTree.parse(sys.argv[1]).iter("testcase")
    if case.get("status") == "run"
    and all(case.find(tag) is None for tag in ("skipped", "failure", "error"))
}
missing = set(sys.argv[2:]) - passed
if missing:
    raise SystemExit("Required tests did not pass: " + ", ".join(sorted(missing)))
