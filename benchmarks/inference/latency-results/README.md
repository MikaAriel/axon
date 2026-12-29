# CPU observations under steady and competing load

[Engine and runner](https://github.com/MikaAriel/axon/commit/ae3bce462beed9eefc2c4df8f069c8e3108278cc) · [Method](../latency.md) · [First pass](forward.json) · [Reversed order](reverse.json)

The installed Release SDK used the portable configuration from the
[original CPU series](../cpu/), GCC 13.3 and the same math DSO. These are
separate runs of the new latency tool. A shared x86-64 Linux host supplied
three distinct logical cores with normal scheduling at nice 10. Each child
pinned its own producer, worker and background thread where applicable.
Other tasks could use the machine. Each row used a fresh process, 100
warmups and 10,000 foreground attempts. All rows used the same synthetic
8 × 64 FP32 input, constant 64 × 64 weights, and a second input for the
background. Maximum foreground absolute error against eager CPU was
7.16 × 10⁻⁷ or smaller. No GPU ran in this series.

Each cell gives the first pass followed by the reverse-order pass. Times
in µs describe delivered results through consumption. Misses include all
requests without a result. The default deadline was 100 µs. The `deadline`
case used 50 µs. See the JSON for decision, queue and worker distributions.

| Case | p50 | p95 | p99 | p99.9 | Max | Misses per 10,000 | Background/s | Peak RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` | 2.282 / 2.293 | 2.314 / 2.311 | 3.479 / 2.473 | 12.818 / 12.077 | 19.233 / 29.966 | 0 / 0 | 0 / 0 | 9284 / 9252 |
| `service` | 11.490 / 11.403 | 17.333 / 12.805 | 22.386 / 19.981 | 38.449 / 26.040 | 91.907 / 85.092 | 0 / 0 | 0 / 0 | 9492 / 9496 |
| `direct_unlimited` | 2.280 / 2.281 | 2.382 / 2.382 | 2.845 / 3.257 | 11.374 / 11.414 | 38.606 / 47.743 | 0 / 0 | 428044 / 414938 | 9472 / 9460 |
| `service_unlimited` | 11.676 / 11.341 | 19.722 / 19.708 | 23.306 / 22.720 | 34.893 / 33.410 | 79.127 / 65.376 | 0 / 2 | 427678 / 425312 | 9608 / 9588 |
| `service_bounded` | 11.375 / 11.355 | 18.284 / 18.066 | 21.582 / 20.190 | 31.832 / 26.821 | 77.137 / 37.959 | 0 / 0 | 12332 / 12479 | 9708 / 9692 |
| `queue` | 8.209 / 8.239 | 9.506 / 9.706 | 15.716 / 15.837 | 32.727 / 22.917 | 99.083 / 29.783 | 0 / 0 | 396655 / 391714 | 9652 / 9612 |
| `deadline` | 11.680 / 11.574 | 19.660 / 20.114 | 23.436 / 24.360 | 32.237 / 33.703 | 48.951 / 41.153 | 0 / 1 | 409714 / 418173 | 9676 / 9688 |
| `admission` | 9.742 / 9.640 | 14.138 / 17.768 | 23.999 / 23.613 | 76.445 / 39.599 | 941.288 / 50.292 | 7149 / 6710 | 371096 / 405742 | 9528 / 9500 |

One outstanding service request under unrestricted background submission
had two expirations in the second pass. Neither expired request produced a
result, so the delivery maximum alone hides those misses. Pacing the
background by a requested 20 µs reduced measured background throughput
from about 425–428k/s to 12–13k/s. The test changed offered load and did
not establish a guarantee. An estimate of 33,333 ns per outstanding
ticket with four slots refused 7,147 and 6,710 attempts respectively. Two
additional first-pass deliveries missed the deadline. This is a deliberately
conservative admission example. Its successful delivery percentiles apply
only to the requests that returned a result.

## Reproduce and check

Follow the [CPU SDK build](../../../docs/inference.md) and choose three
available CPU IDs in `CPUS`. Run the following in the checkout.

```sh
ctest --test-dir build -R '^sdk_installed$' --output-on-failure
binary=build/sdk-test/prefix/bin/axon_infer_latency
for order in forward reverse; do
    set --
    if [ "$order" = reverse ]; then
        set -- --cases admission deadline queue service_bounded service_unlimited direct_unlimited service cpu
    fi
    taskset -c "$CPUS" nice -n 10 python3 -B benchmarks/inference/latency.py \
        --binary "$binary" --samples 10000 --warmup 100 --deadline-ns 100000 "$@" > "$order.json"
done
python3 -B benchmarks/inference/audit_latency.py --forward forward.json --reverse reverse.json
```

The [audit](../audit_latency.py) checks recorded fields and pairs, then
asks the existing adaptive policy about direct CPU execution versus one
service slot, or a CUDA chain versus Lt for GPU reports. The direct CPU
control was retained in both passes. The audit does not independently
rerun outputs, verify external load, publish profiles or alter dispatch.
Changing the device, workload, admission assumptions, model, or software
requires fresh measurements. The CPU observations give no bounds on CUDA
execution. [Triton compiler output](triton.json) covers an offline kernel
probe only. Neither device was tested for CUDA execution, SM scheduling,
physical PCIe traffic, VRAM, contention or latency.
