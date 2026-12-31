"""Validate the published measurements and reproduce all summary tables on CPU."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import metal_verify as core
import offer_pair_verify as arrivals
import train_input_verify as training
import trt_pair_verify as trt

ROOT = Path(__file__).resolve().parent / "metal-results"
GPUS = {"sm120": "NVIDIA RTX PRO 4000 Blackwell", "sm86": "NVIDIA RTX A4000"}
DEVICES = ("cpu1", "cpu4", *GPUS)
SHAPES = {
    "mlp-8-64": [8, 64],
    "mlp-1-256": [1, 256],
    "attention-32-64": [32, 64],
    **{f"mnist-{n}": [n, 784] for n in (1, 32, 128)},
}
BASE = "3143848deeda38a30ee300b010532de18e596590"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def exact_keys(data, keys):
    require(set(data) == set(keys), f"missing or extra cases {set(data) ^ set(keys)}")


def fixtures(data):
    exact_keys(data, SHAPES)
    for name, shape in SHAPES.items():
        meta = data[name]
        kind = name.split("-")[0]
        expected = [shape[0], 10] if kind == "mnist" else shape
        require(
            meta["workload"] == kind
            and meta["shape"] == shape
            and meta["output"] == expected
            and meta["seed"] == 1976
            and meta["count"] == 32,
            "unexpected model dimensions or seed",
        )
        exact_keys(meta["hashes"], ("model.axir", "model.onnx", "weights.pt", "x.bin", "y.bin"))
        require(
            all(re.fullmatch("[0-9a-f]{64}", h) for h in meta["hashes"].values()), "bad artifact digest"
        )


def identity(device, fixture, hashes, r):
    require(
        r["device"] == ("cuda" if device in GPUS else "cpu")
        and r["threads"] == (4 if device == "cpu4" else 1)
        and r["samples"] == 2000
        and r["fixture"] == fixture
        and r["input_sha256"] == hashes["x.bin"]
        and r["model_sha256"] == hashes["model.axir"],
        "changed workload or platform",
    )


def inference(device, fixture, group, meta, *, bridge=False, compiled=False):
    gpu = device in GPUS
    target = "axon" if fixture.startswith("attention") else "replay" if gpu else "fused"
    if bridge:
        target = "bridge"
    modes = ["eager", "graph" if gpu else "ort", target]
    if compiled:
        modes = ["compile", "aoti", "bridge", "fused"]
        require(
            device == "cpu1" and fixture == "mlp-8-64" and not bridge, "unexpected compiler comparison"
        )
        packages = {(r["aoti_sha256"], r["aoti_build_ns"]) for r in group}
        require(
            len(packages) == 1
            and re.fullmatch("[a-f0-9]{64}", group[0]["aoti_sha256"])
            and core.positive(group[0]["aoti_build_ns"]),
            "compiled package drift",
        )
    require([r["mode"] for r in group[: len(modes)]] == modes, "wrong primary modes")
    for r in group:
        identity(device, fixture, meta["hashes"], r)
        if r.get("gpu_model"):
            require(r["gpu_model"] == GPUS.get(device), "different GPU in measurement")
        if gpu:
            require(core.positive(r["vram_sampled_bytes"]), "missing GPU memory sample")
    summary = core.summarize(group)
    require(
        summary["target"] == target and not any(r.get("audit_order") for r in group), "wrong comparator"
    )
    for mode, stats in summary["medians"].items():
        trials = [r for r in group if r["mode"] == mode]
        yield dict(
            platform=device,
            fixture=fixture,
            mode=mode,
            processes=len(trials),
            **{f"to_{n}_ms": v for n, v in stats["elapsed_ms"].items()},
            **{f"{n}_us": v for n, v in stats["warm_us"].items()},
            max_us=stats["observed_max_us"],
            calls_per_s=stats["throughput"],
            max_rss_mib=stats["rss_mib"],
            sampled_vram_mib=max(r["vram_sampled_bytes"] for r in trials) / 2**20 if gpu else None,
            max_abs=max(r["max_abs"] for r in trials),
            top1_errors=trials[0].get("top1_mismatch"),
        )
    for base, pair in summary["comparisons"].items():
        yield dict(
            platform=device,
            fixture=fixture,
            base=base,
            target=target,
            pairs=summary["rounds"],
            ratio_1024=pair["total_1024_speedup"],
            ci025=pair["ci95"][0],
            ci975=pair["ci95"][1],
            wins_1024=pair["total_wins"],
            ratio_p50=pair["p50_speedup"],
            worse_p99=pair["p99_regressions"],
        )


def service(device, report, model):
    require(
        report["device"] == "cuda"
        and report["gpu"] == GPUS[device]
        and report["copy_kind"] == "h2d"
        and report["replay"] is False
        and report["axir_sha256"] == model
        and report["warmup"] == 50
        and report["rounds"] == 3
        and report["releases"] == 48,
        "different arrival protocol",
    )
    rows = arrivals.verify(report)
    for case in report["cases"]:
        for row in rows:
            if all(case[k] == row[k] for k in ("period_us", "burst", "load")):
                windows = [w["foreground"] for w in case["windows"] if w["backend"] == row["backend"]]
                counts = {
                    k: sum(w[k] for w in windows) for k in ("busy", "expired", "late", "producer_late")
                }
                worst = max(
                    (w["arrival_to_consume_ns"]["max"] for w in windows if w["delivered"]), default=None
                )
                yield dict(platform=device, **row, **counts, max_ns=worst)


def tensorrt(device, case, records):
    (result,) = trt.verify(map(json.dumps, records), paired=True)
    require(case == result["case"], "unexpected TensorRT model")
    measures = result["process_medians"]
    key = "direct_over_axon"
    ratio = result["comparisons"][key]
    interval = result["pair_bootstrap_95"][key]
    return dict(
        platform=device,
        fixture=case,
        pairs=result["pairs"],
        **{
            f"{name}_{q}_us": row[q + "_ns"] / 1000
            for name, row in measures.items()
            for q in ("p50", "p95", "p99")
        },
        ratio_p50=ratio["median_speedup"],
        ci025=interval[0],
        ci975=interval[1],
        wins_p50=ratio["p50_wins"],
        worse_p99=ratio["p99_regressions"],
    )


def controls(device, trials, meta):
    expected = [
        "bridge",
        "session",
        "ort" if device in GPUS else "axon",
        "build",
        "aoti",
        "compile",
        "compile",
    ]
    require([r["mode"] for r in trials] == expected, "incomplete diagnostic controls")
    for index, r in enumerate(trials):
        identity(device, "mlp-8-64", meta["hashes"], r)
        build = r["mode"] == "build"
        if build:
            require(core.positive(r["build_ns"]), "missing compiler time")
        else:
            core.check_timing(r)
            require(
                r["route"] == (r["mode"] if r["mode"] != "session" else "cpu-fused"), "changed route"
            )
        yield dict(
            platform=device,
            mode=r["mode"],
            trial=2 if index == 6 else 1,
            route=r.get("route"),
            build_ms=r["build_ns"] / 1e6 if build else None,
            to_1_ms=None if build else r["elapsed_ns"][0] / 1e6,
            to_1024_ms=None if build else r["elapsed_ns"][3] / 1e6,
            p50_us=None if build else r["warm_ns"]["p50"] / 1e3,
            p99_us=None if build else r["warm_ns"]["p99"] / 1e3,
        )


def ordered_diagnostic(data):
    """Keep the instrumented replays outside both latency comparisons."""
    exact_keys(data["order"], ("cpu1", *GPUS))
    for device, by_name in data["order"].items():
        exact_keys(by_name, SHAPES)
        for name in SHAPES:
            rows = by_name[name]
            gpu = device in GPUS
            fixed = "axon" if name.startswith("attention") else "replay" if gpu else "fused"
            require(
                [r["mode"] for r in rows] == ["eager", "graph" if gpu else "ort", fixed, "bridge"],
                "missing diagnostic runner",
            )
            for r in rows:
                identity(device, name, data["fixtures"][name]["hashes"], r)
                require(
                    r["audit_order"] is True and r.get("gpu_model") == GPUS.get(device),
                    "wrong diagnostic device or scope",
                )
            core.summarize(rows, rounds=1)
            yield dict(
                platform=device,
                fixture=name,
                routes=len(rows),
                reductions_checked=sum(4096 + 100 + r["samples"] for r in rows),
                max_abs=max(r["max_abs"] for r in rows),
            )


def telemetry(samples):
    """Partial device snapshots including idle intervals. Never infer energy per call."""
    exact_keys(samples, GPUS)
    for device in GPUS:
        rows = samples[device]
        require(
            rows
            and all(
                len(row) == 6
                and all(type(x) in (int, float) and x >= 0 for x in row[:3])
                and all(type(x) is bool for x in row[3:])
                for row in rows
            ),
            "invalid GPU snapshots",
        )
        temps, clocks, power, software, hardware, capped = zip(*rows, strict=True)
        yield dict(
            platform=device,
            samples=len(rows),
            min_c=min(temps),
            max_c=max(temps),
            min_sm_mhz=min(clocks),
            max_sm_mhz=max(clocks),
            max_observed_w=max(power),
            sw_thermal_samples=sum(software),
            hw_thermal_samples=sum(hardware),
            power_cap_samples=sum(capped),
        )


def contrasts(pairs):
    """The unit is a device/thread budget and shape, not an individual call."""
    for devices, base in [
        (("cpu1", "cpu4"), "eager"),
        (("cpu1", "cpu4"), "ort"),
        (GPUS, "eager"),
        (GPUS, "graph"),
    ]:
        rows = [r for r in pairs if r["platform"] in devices and r["base"] == base]
        require(len(rows) == 12, "incomplete contrast")
        yield dict(
            platform="cuda" if "sm120" in devices else "cpu",
            base=base,
            conditions=len(rows),
            shorter_to_1024=sum(r["ratio_1024"] > 1 for r in rows),
            shorter_p50=sum(r["ratio_p50"] > 1 for r in rows),
            no_worse_p99_in_all_pairs=sum(r["worse_p99"] == 0 for r in rows),
        )


def audit(data):
    require(data["schema"] == "axon.metal.v1" and data["runtime"] == BASE, "unrecognized experiment")
    fixtures(data["fixtures"])
    require(
        data["quality"] == {"test_correct": 9709, "test_count": 10000}, "unexpected MNIST reference"
    )
    require(
        len(
            {
                meta["hashes"]["weights.pt"]
                for key, meta in data["fixtures"].items()
                if key.startswith("mnist-")
            }
        )
        == 1,
        "changed classifier weights",
    )
    exact_keys(data["inference"], DEVICES)
    exact_keys(data["controls"], ("cpu1", *GPUS))
    tables = {
        name: []
        for name in (
            "inference",
            "pairs",
            "python",
            "python-pairs",
            "controls",
            "training",
            "arrivals",
            "tensorrt",
            "activity",
        )
    }
    tables["order"] = list(ordered_diagnostic(data))
    tables["telemetry"] = list(telemetry(data["telemetry"]))
    tables["compiled"] = []
    tables["compiled-pairs"] = []
    for row in inference(
        "cpu1", "mlp-8-64", data["compiled"], data["fixtures"]["mlp-8-64"], compiled=True
    ):
        tables["compiled" if "mode" in row else "compiled-pairs"].append(row)
    for device in DEVICES:
        group = data["inference"][device]
        exact_keys(group, SHAPES)
        for name in SHAPES:
            for row in inference(device, name, group[name], data["fixtures"][name]):
                tables["inference" if "mode" in row else "pairs"].append(row)
    tables["contrasts"] = list(contrasts(tables["pairs"]))
    exact_keys(data["python"], ("cpu1", *GPUS))
    for device in ("cpu1", *GPUS):
        group = data["python"][device]
        selected = SHAPES if device == "cpu1" else ("mlp-8-64",)
        exact_keys(group, selected)
        for name in selected:
            for row in inference(device, name, group[name], data["fixtures"][name], bridge=True):
                tables["python" if "mode" in row else "python-pairs"].append(row)
    mlp = data["fixtures"]["mlp-8-64"]
    for device in ("cpu1", *GPUS):
        tables["controls"].extend(controls(device, data["controls"][device], mlp))
    for field in ("training", "arrivals", "tensorrt", "activity"):
        exact_keys(data[field], GPUS)
    require(len({x["inputs_sha256"] for x in data["arrivals"].values()}) == 1, "different input traces")
    for device, name in GPUS.items():
        train = data["training"][device]
        require(train["device"] == name, "different training GPU")
        tables["training"].extend(training.verify(train))
        tables["arrivals"].extend(
            service(device, data["arrivals"][device], mlp["hashes"]["model.axir"])
        )
        plans = data["tensorrt"][device]
        exact_keys(plans, ("mlp", "resnet18-b1", "resnet18-b32"))
        for case in sorted(plans):
            tables["tensorrt"].append(tensorrt(device, case, plans[case]))
        activity = data["activity"][device]
        exact_keys(activity, ("normal", "replay"))
        for mode, a in sorted(activity.items()):
            spans = a["kernel_intervals_ns"]
            require(
                a["source"] == "cupti"
                and a["vendor_dropped"] == 0
                and a["calls"] == 1
                and a["kernel_count"] == len(spans) > 0
                and sum(s[1] for s in spans) == a["kernel_ns"]
                and a["h2d_bytes"] == a["d2h_bytes"] == 2048,
                "incomplete GPU activity record",
            )
            tables["activity"].append(
                dict(
                    platform=device,
                    mode=mode,
                    **{k: v for k, v in a.items() if k != "kernel_intervals_ns"},
                )
            )
    for case in ("mlp", "resnet18-b1", "resnet18-b32"):
        left, right = [data["tensorrt"][gpu][case][0]["receipt"] for gpu in GPUS]
        require(left["files"] == right["files"], "different TensorRT inputs across devices")
    return tables


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue()


def diagnostics(data, primary):
    """Verify the separate short trials. Never combine their times with the ten-pair runs."""
    exact_keys(data, ("inference", "tensorrt", "arrivals", "training"))
    for section in data.values():
        exact_keys(section, GPUS)
    result = []
    for device, gpu in GPUS.items():
        pilots = data["inference"][device]
        exact_keys(pilots, SHAPES)
        for name, group in pilots.items():
            for row in group:
                identity(device, name, primary["fixtures"][name]["hashes"], row)
            core.summarize(group, rounds=1)
        earlier = data["arrivals"][device]
        require(earlier["gpu"] == gpu, "unexpected arrival device")
        arrivals.verify(earlier)
        exact_keys(data["tensorrt"][device], primary["tensorrt"][device])
        for case, group in data["tensorrt"][device].items():
            (report,) = trt.verify(map(json.dumps, group))
            require(
                report["case"] == case
                and report["pairs"] == 2
                and group[0]["receipt"] == primary["tensorrt"][device][case][0]["receipt"],
                "different diagnostic TensorRT plan",
            )
            for mode, stats in report["process_medians"].items():
                result.append(
                    dict(
                        platform=device,
                        fixture=case,
                        mode=mode,
                        pairs=report["pairs"],
                        repeats=report["repeats"],
                        p50_us=stats["p50_ns"] / 1000,
                        p99_us=stats["p99_ns"] / 1000,
                    )
                )
        loaders = data["training"][device]
        exact_keys(loaders, ("2", "4"))
        for count, report in loaders.items():
            require(
                report["device"] == gpu
                and report["arguments"]
                == dict(batches=[128], epochs=4, workers=int(count), samples=1283, seeds=1),
                "different loader trial",
            )
            (pair,) = report["paired"]
            require(pair["seed"] == 7731 and pair["batch"] == 128, "different loader inputs")
            training.bench.check_matched(pair["runs"])
            for trial in pair["runs"]:
                training.same(trial["samples_per_s"], report["samples_per_s"]["128"][trial["route"]])
    return result


def read_archive(folder, name):
    raw = (folder / f"{name}.json.gz").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(
        (folder / f"{name}.sha256").read_text().split() == [digest, f"{name}.json.gz"],
        "changed measurements",
    )
    data = json.loads(gzip.decompress(raw))
    json.dumps(data, allow_nan=False)
    return data


def render(tables, output):
    payload = json.dumps(tables, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("metal_view.html.in").read_text()
    output.write_text(template.replace("@@JSON@@", payload), encoding="utf-8")


def run(folder, write=False, html=None):
    data = read_archive(folder, "measurements")
    tables = audit(data)
    pilots = read_archive(folder, "diagnostics")
    tables["tensorrt-controls"] = diagnostics(pilots, data)
    tables["loader-controls"] = [
        dict(
            platform=device,
            workers=n,
            seeds=1,
            batch=128,
            samples=1283,
            **{key: loaders[str(n)]["samples_per_s"]["128"][key] for key in training.bench.ROUTES},
        )
        for device, loaders in pilots["training"].items()
        for n in (2, 4)
    ]
    for name, rows in tables.items():
        expected = csv_text(rows)
        path = folder / f"{name}.csv"
        if write:
            path.write_text(expected)
        else:
            require(path.read_text() == expected, f"outdated table {name}")
        print(name, len(rows))
    if html:
        render(tables, html)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ROOT)
    cli.add_argument("--write", action="store_true", help="replace derived tables in this folder")
    cli.add_argument("--html", type=Path, help="render an offline interactive comparison")
    args = cli.parse_args()
    run(args.folder, args.write, args.html)
