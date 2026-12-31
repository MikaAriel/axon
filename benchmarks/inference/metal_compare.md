# Paired warm latency

Choose both routes and the round count before running [metal.py](metal.py). Save a complete JSONL file for each device, model, thread budget and build. Compare any two routes in one file from the repository root.

```sh
python3 benchmarks/inference/metal_compare.py mlp.jsonl --base replay --target single-replay
python3 benchmarks/inference/test_metal_compare.py
```

[metal_compare.py](metal_compare.py) verifies the full alternating order with [metal_verify.py](metal_verify.py). It requires the current audit flag, GPU product and a VRAM sample for CUDA, stable package metadata for AOTInductor, and session evidence for native Python. If the policy selects different routes across trials, the output counts them and the comparison applies to the policy. A product name alone cannot establish physical machine or software identity. Keep the job manifest with the measurements.

For each of p50 and p99, the tool pairs fresh processes by round and divides the baseline latency by the target latency. A win means the target was faster. The reported speedup is the median of the ratios. The two microsecond columns are separate medians. The 95% percentile interval uses 10,000 bootstrap resamples of rounds with seed 8711. The default expects ten complete rounds. With an explicit smaller count such as `--rounds 2`, the interval is null.

These are descriptive, per-comparison intervals. They assume independent rounds and do not correct for selecting a winner across many trials. Check chosen routes again on independent runs. The intervals do not bound individual requests or deadline misses.
