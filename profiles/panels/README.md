# Reviewed CPU constant-matrix profiles

[Collection and runtime guide](../../docs/automatic-runtime.ko.md) · [Raw observations](../../benchmarks/panels/) · [Review tool](../../tools/panel_profile.py)

Place reviewed `axon.panel-policy.v1` records here. Keep local cache files and raw single-boot trials outside this directory. A reviewed record embeds timings from at least three distinct boot tokens for one matching workload and build. The reviewer recalculates each choice and requires agreement. There is no shared decision from a single boot.

```bash
python3 tools/panel_profile.py review boot1.json boot2.json boot3.json --directory profiles/panels
export AXON_PANEL_PROFILE_DIR="$PWD/profiles/panels"
```

Use the filename printed by the reviewer as the value of `--policy` in `python3 tools/panel_profile.py verify --policy FILE boot1.json boot2.json boot3.json`. The runtime uses the filename to match the environment and array layout. No user matrix values are stored.
