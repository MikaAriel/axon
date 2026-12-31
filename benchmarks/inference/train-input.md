# Feeding a PyTorch CUDA classifier

[train_input.py](train_input.py) compares five ways to supply a classifier with
a fixed 64-to-32 dense projection of synthetic signals. All routes use the same
PyTorch CUDA linear classifier, cross-entropy, backward pass and SGD step.
AXON executes the CPU projection only. The fixed transform is part of this
fixture and has no trainable parameters. The experiment measures a specific
data pipeline. It cannot establish general training acceleration.

| Route | Input preparation on each step |
|---|---|
| `torch_cpu` | Pinned DataLoader batch, CPU torch.mm into a pinned output, asynchronous H2D |
| `numpy` | Same batches and transfers, NumPy matmul into a pinned output |
| `axon` | Copy each input to a bound BufferPool block, prepare_matmul plan into a pinned output, asynchronous H2D |
| `torch_gpu` | Pinned DataLoader batch, asynchronous H2D, CUDA matrix multiply |
| `resident` | Use already projected features and labels stored on the GPU, with no loader. This reference omits recurring preparation. |

Pass `--additional-routes` to include two more measurements.

| Route | Input preparation |
|---|---|
| `axon-direct` | Read the pinned DataLoader batch through its NumPy view. AXON's synchronous CPU `matmul` writes into the pinned output used for asynchronous H2D. |
| `axon-resident` | Once per trial, project all training rows into a pinned destination with AXON, then upload the projected features and labels. Each step slices these GPU tensors. |

The CPU routes reuse two host destinations, fencing the previous H2D read before
each overwrite when streaming. The `axon` route has separate plans for full and
short batches, including each destination. Its input copy is charged to that
route. The direct variant removes this explicit copy and uses the unbound
matmul API, so its timing difference includes the change in dispatch. The
loader and H2D still move data. A shared DataLoader uses
unshuffled synthetic rows in all epochs and persistent workers when enabled.
Input storage and CUDA matmul are FP32 with TF32 disabled. All synthetic
products and sums are exactly representable in FP32.

The resident variants are only applicable to immutable projections, input
rows, labels and order. The `axon-resident` cache belongs to a single trial.
Every seed and batch-size trial rebuilds it. The cache excludes the 512
validation rows. Its `cache_sha256` covers the training inputs, projection
matrix, computed features and training labels in that order. The synchronized
`pipeline_prepare_ms` includes the CPU projection, digest and upload. Report
that cost alongside warm throughput, especially for short runs. For a total
including setup, add `pipeline_prepare_ms` to the sum of epoch `wall_ms`.
This still excludes the shared loader startup, audit and validation.

## Running the experiment

Build the [AXON Python extension](../../docs/python.ko.md) against the Python
interpreter used for testing. Keep the extension, its Python helpers and
libaxon_math.so together. Install NumPy and a GPU-compatible PyTorch build.
Pin the benchmark and all workers to the same reserved CPU budget across
comparisons. Run on one authorized idle GPU at a time. The process requires a
full GPU UUID and checks for display activity and competing GPU processes.
The check cannot discover a reservation or exclude a new process.

From the repository root, after choosing an idle GPU and a dedicated output directory,

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?set full UUID}"
export PYTHONPATH="$PWD/build"
for workers in 0 2 4; do
  python3 -B benchmarks/inference/train_input.py --workers "$workers" \
    --seeds 5 --batches 32 128 --samples 4099 --epochs 4 \
    > "train-input-$workers.json" || exit 1
done
```

For the seven-route comparison use the same environment and a separate file.

```sh
python3 -B benchmarks/inference/train_input.py --additional-routes --workers 0 \
  --batches 32 128 --samples 4099 --epochs 4 > train-input-extended.json
python3 -B benchmarks/inference/train_input_verify.py train-input-extended.json > train-input-extended.csv
```

For a short integration check, use `--workers 0 --seeds 1 --batches 32 --samples 1027`.
An independent worker-count pilot may use `--seeds 1 --batches 128 --samples 1283`.
Keep pilots separate from the full paired results. The offline checks run
from `benchmarks/inference` with `python3 -B -m unittest -v test_train_input`.
They do not train a model or use CUDA. The native projection check needs the extension.

## Reading the JSON

- Default seeds run from 7731 through 7735, or through 7737 with
  `--additional-routes`. Each seed rotates the route order.
  Compare the same batch, seed, worker count and fixture hash.
  Results share one process per invocation. The full run balances route
  position. It does not estimate cross-process startup variance.
- An untimed audit checks every feature and label against an integer oracle,
  and compares the initial parameters, first ten outputs, losses, gradients
  and updates by SHA-256. Timed training restarts from the same initialization.
  Each epoch checks ordered IDs, partial batch size and update count. Final
  weights, last-batch loss, held-out loss and accuracy must match exactly.
  A mismatch aborts the run. Only use complete JSON from a successful process.
- `loader_first_pass_ms` includes the common initial DataLoader traversal.
  `pipeline_prepare_ms` includes route-specific setup. `first_step_ms` is a
  synchronized step after the audit. The first training epoch includes this
  extra wait and is reported separately. This is a warm training experiment.
- `samples_per_s` uses all subsequent training samples divided by synchronized
  training wall time. The top-level summary takes medians across seeds.
  Compare paired ratios before pooling results. `mean_step_ms` includes input
  supply. `next_ms` measures host time requesting batches, which can overlap
  queued GPU work. It does not directly measure GPU idle time.
- `train_ms_to_target` sums training time through the first epoch at or above
  80% synthetic validation accuracy, or remains null if the target is missed.
  The 512 validation rows never enter optimization. Preparation, validation
  and audit costs are outside the reported training wall times.
  `peak_allocated` is in bytes and covers live allocations tracked by PyTorch
  during the run. It excludes the caching allocator's free blocks and cannot
  be used as total device or host memory.

## Verify the full comparison

Use [train_input_verify.py](train_input_verify.py) with the original JSON files.
NumPy is required to reconstruct the fixture. The verifier needs no GPU,
PyTorch installation or native extension.

```sh
python3 -B benchmarks/inference/train_input_verify.py train-input-0.json train-input-2.json train-input-4.json > train-input.csv
```

Pass only completed reports. Each file must contain both batch sizes, the
paired seeds, 4,099 training samples, four epochs and all routes in their
scheduled rotation. The base protocol requires five seeds and five routes.
The extended protocol requires seven of each and a matching cache digest
reconstructed from the integer oracle. A report covers one worker count. The
verifier rejects short pilots and recomputes fixture SHA-256, elapsed times,
throughput, update counts and time to the accuracy target. It checks matched
training evidence for all routes. Agreement between recorded hashes cannot
prove that a run happened or authenticate the source of a report.

Each report yields ten CSV rows, or fourteen with the extra routes.
`paired_axon_over_route` is the median of
within-seed throughput ratios using the original `axon` route as numerator.
A value above one favors that original route.
`axon_wins` counts strict wins against that row's route. Dividing two
medians of `samples_per_s` need not give the same result. The first epoch,
mean warm epoch, mean warm host wait per epoch and final held-out accuracy
columns show medians over seeds. Peak allocated bytes use the maximum.
`train_ms_to_target` is blank unless all scheduled seeds reached the target.
