#!/usr/bin/env python3
"""Verify the archived Fabric experiment without contacting a peer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT.parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from benchmark_fabric import checksum, require
from fabric_llama import validate
from verify_llama_baseline import FIXED, unique


def integrity():
    manifest = {}
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        require(name not in manifest, "duplicate checksum")
        manifest[name] = digest
    files = {str(p.relative_to(ROOT)):p for p in ROOT.rglob("*")
             if p.is_file() and p.suffix in (".csv",".gz",".json")}
    require(manifest.keys()==files.keys(), "incomplete manifest")
    for name, p in files.items():
        require(not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==manifest[name],
                "changed capture "+name)


def delta():
    size = 1048576
    expected = []
    for device in (0,1):
        records = []
        data = bytearray(size)
        for i,(offset,n) in enumerate(((0,4),(8192,4096),(size-131072,131072))):
            data[offset:offset+n] = bytes([41+i])*n
            records.append(dict(offset=offset,version=i+2,committed_payload=n,h2d=n*device,
                                diagnostic_d2h=size*device,rejected_payload=2*n,checksum=checksum(data),
                                stale_rejected=True,corrupt_rejected=True))
        expected.append(dict(device=device,extent=size,records=records))
    for name in ("blackwell","gb10"):
        data = json.loads((ROOT/"delta"/(name+".json")).read_bytes(),object_pairs_hook=unique)
        require(data==expected, "delta mismatch")


def historical_format():
    # Parse existing single-node captures only. No distributed LLM measurement.
    for trial in (1,2,3):
        for n in (32,128):
            for layers in (24,99):
                path = ROOT.parent/"heterogeneous-20261228"/"llm"/f"llm-{trial}-{n}-{layers}.json"
                row = json.loads(path.read_bytes(),object_pairs_hook=unique)
                validate(row,dict(model_sha256=FIXED["model_sha256_declared"],ftype=FIXED["ftype"]),n,trial)


def compare(csv, script, *args):
    output = subprocess.check_output([sys.executable,"-B",TOOLS/(script+".py"),*args],timeout=240)
    require(output.splitlines()==(ROOT/(csv+".csv")).read_bytes().splitlines(), "table mismatch "+csv)
    print(csv, len(output.splitlines())-1, "rows verified")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",action="store_true",help="regenerate products with NumPy FP64")
    parser.add_argument("--planner",type=Path,help="run C++ planner in archived-time mode")
    args=parser.parse_args()
    integrity()
    delta()
    historical_format()
    compare("link","verify_fabric_link",ROOT/"link")
    compare("nccl","verify_fabric_nccl",ROOT/"nccl")
    compare("calibration","verify_fabric_runs",ROOT,"--calibration")
    compare("product","verify_fabric_runs",ROOT,*(["--reference"] if args.reference else []))
    compare("staged","verify_fabric_runs",ROOT,"--staged")
    compare("holdout","plan_fabric",ROOT)
    if args.planner:
        compare("planner","plan_fabric",ROOT,"--planner",args.planner.resolve())
    print("Delta and historical format checks passed. NumPy:",args.reference,"C++:",bool(args.planner))


if __name__=="__main__":
    main()
