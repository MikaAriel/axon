# Reviewed device settings

[Collection and API guide](../../docs/device-profiles.ko.md) · [Measurements](../../benchmarks/devices/INDEX.md)

Keep only reviewed settings in this directory. The default catalogue is empty. To test a proposal, create `<target>.json` in a separate directory. Copy the hardware and build identities from the measured records. The following values are placeholders.

```json
{
  "schema": "axon.device-rules.v1",
  "target": "example-board",
  "hardware_key": "0000000000000000",
  "runtime_build": "0000-Release",
  "math_build": "0000-Release",
  "rules": [{
    "profile": "throughput", "precision": 32, "side": 16,
    "depth": 4, "queue": 8,
    "max_p99_ns": 2000000, "max_managed_bytes": 32768,
    "evidence": ["20260101T000000Z", "20260102T000000Z", "20260103T000000Z"]
  }]
}
```

Validate the proposal with `python3 tools/device_profile.py review /path/to/example-board.json benchmarks/devices`. Only after review, place the file here and reconfigure the build. When this directory contains rules, CMake uses a host Python interpreter to verify their evidence. The generated C++ table needs no interpreter or JSON parser on the target.

Use independent validation runs after selecting the candidate. Each referenced file must include the fixed-pool baseline at depth 1 and queue 1 and the proposed fixed-pool case. Collect at least five paired rounds of at least 100 batches per condition on each of three different boots. Disable tracing. The checker requires matching hardware, binaries and workload, improvement on every boot, at least 5% median paired improvement overall, and the specified latency and memory limits in every candidate round. The latency objective compares per-round p99. The throughput objective compares requests per second. Keep one rule per objective, shape and precision. Thresholds above are examples.

A matching rule supplies queue capacity and pipeline depth only. Explicit caller choices take priority. Hardware or build changes, unsupported layouts and conflicting rules fall back to generic sizing. Historical records and local tuning caches cannot qualify as evidence.
