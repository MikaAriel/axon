# Constant-matrix CPU panel measurements

[Catalog](../PROFILES.md) · [Replay and timing tables](../auto-fleet-20261227/) · [Reviewed policies](../../profiles/panels/)

Each `<target>/<YYYYMMDD>-<fingerprint>.json` stores one local measurement for a constant right operand. The date describes the collection day in UTC. The record preserves the runtime fingerprint, boot token, array layout, candidate preparation costs and paired timings. The target directory is a label for readers. AXON uses the environment and layout in the record to match a workload.

```bash
python3 tools/profile_catalog.py --kind panel --json
for file in benchmarks/panels/*/*.json; do python3 tools/panel_profile.py check "$file" || exit 1; done
```

To repeat a measurement on a supported CPU, use a fresh filename and a core in the process affinity mask.

```bash
python3 tools/panel_profile.py collect --cpu 2 --side 128 --precision 64 --calls 10000 --output boot1.json
```

AXON keeps local decisions in `panel-<key hash>.json` when a cache directory is configured. Publishing a measurement here leaves runtime defaults unchanged. Review requires matching evidence across at least three independent boots.
