# Reviewed Python settings

[Measurements](../../benchmarks/python/) · [Collection guide](../../docs/python.ko.md#python-프로파일) · [Reviewer](../../tools/python_profile.py)

Keep reviewed `axon.python-policy.v1` files here. The initial measurements come from a single boot, so this directory has no shared policy yet.

Run these commands at the repository root with a target that has comparable measurements from at least three independent boots. Each file must have the same execution environment, measurement protocol and matrix layout. Use the same ordered list of files when verifying an export.

```bash
target=board-a
policy="profiles/python/$target.json"
python3 tools/python_profile.py review benchmarks/python/"$target"/*.json --policy "$policy"
python3 tools/python_profile.py verify benchmarks/python/"$target"/*.json --policy "$policy"
export AXON_PYTHON_PROFILE="$PWD/$policy"
```

The reviewer recalculates the direct and prepared crossover separately for first use and subsequent use. A profile covers the measured call range. Explicit provider, method and device choices take priority. A local export made with `--local` is bound to its original boot and requires an explicit path in `axon.Runtime(profile=...)`. Store these local exports outside the shared directory.
