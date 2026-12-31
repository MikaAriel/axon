"""One Python deployment process, invoked by metal.py in a trusted fixture directory."""

import ctypes as ct
import json
import os
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np


def prepare(mode, device, meta, threads, lib):
    if mode == "ort":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("ORT GPU provider missing")
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            providers = [("CUDAExecutionProvider", {"use_tf32": "0"})]
        session = ort.InferenceSession("model.onnx", opts, providers=providers)
        session.disable_fallback()
        if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("unexpected ORT placement")
        return lambda x: session.run(["y"], {"x": x})[0]
    if mode in ("native-python", "fixed-python"):
        sys.path.insert(0, str(lib))
        import axon

        if mode == "fixed-python":
            return axon.load_cpu("model.axir", fuse=True).run

        # Each fresh process gets a fresh private cache, even on repeated trials.
        import tempfile
        with tempfile.TemporaryDirectory(dir=".") as root:
            session = axon.prepare("model.axir", cpu_threads=threads, expected_calls=1024,
                                   profiles=Path(root).resolve())
        return session.run
    if mode == "bridge":
        from metal_bridge import Bridge

        return Bridge(
            lib / "libaxon_metal_bridge.so",
            "model.axir",
            meta["shape"],
            device,
            replay=device == "cuda" and meta["workload"] != "attention",
            fused=device == "cpu" and meta["workload"] != "attention",
            output_width=meta["output"][1],
        )
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("expected one GPU")
    if mode == "aoti":
        import torch._inductor.codecache

        net = torch._inductor.aoti_load_package(os.environ["METAL_AOTI"])
    else:
        from metal_fixture import classifier, model

        net = classifier() if meta["workload"] == "mnist" else model(meta["shape"][1], meta["workload"])
        net.load_state_dict(torch.load("weights.pt", map_location="cpu", weights_only=True))
        net.eval().to(device)
    if mode == "build":
        package = torch.export.export(net, (torch.zeros(meta["shape"], device=device),))
        start = now()
        torch._inductor.aoti_compile_and_package(package, package_path=os.environ["METAL_AOTI"])
        print(json.dumps(dict(build_ns=now() - start)))
        return
    if mode == "compile":
        net = torch.compile(net, backend="inductor", fullgraph=True, dynamic=False)
    if mode == "graph":
        if device != "cuda":
            raise RuntimeError("graph requires CUDA")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        host = torch.empty(meta["shape"], pin_memory=True)
        out = torch.empty(meta["output"], pin_memory=True)
        with torch.cuda.stream(stream):
            buf = torch.zeros_like(host, device=device)
            for _ in range(3):
                net(buf)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = net(buf)

        def call(x, _keep=net):
            host.copy_(torch.from_numpy(x))
            with torch.cuda.stream(stream):
                buf.copy_(host, non_blocking=True)
                graph.replay()
                out.copy_(y, non_blocking=True)
            stream.synchronize()
            return out.numpy()

        return call
    return lambda x: net(torch.from_numpy(x).to(device)).cpu().numpy()


def run(argv):
    device, mode, epoch, repeats, nt, libs = argv
    meta = json.loads(Path("meta.json").read_text())
    inputs = np.fromfile("x.bin", dtype="<f4").reshape(32, *meta["shape"])
    epoch, repeats, nt, libs = int(epoch), int(repeats), int(nt), Path(libs)
    consumer = ct.CDLL(str(libs / "libaxon_metal_consume.so")).metal_consume
    consumer.restype = ct.c_double
    consumer.argtypes = [ct.c_void_p, ct.c_size_t]
    start = now()
    fn = prepare(mode, device, meta, nt, libs)
    if mode == "build":
        return
    ready = now()

    def timed(i):
        y = fn(inputs[i % 32])
        if y.dtype != np.float32 or not y.flags.c_contiguous:
            raise RuntimeError("output layout")
        return consumer(y.ctypes.data, y.size)

    if os.environ.get("METAL_AUDIT_ORDER") == "1":
        order = np.empty(4196 + repeats, dtype="<f8")
        base = timed
        position = 0

        def timed(i):
            nonlocal position
            value = base(i)
            order[position] = value
            position += 1
            return value
    else:
        order = None
    acc = timed(0)
    done = now()
    elapsed = [done - epoch]
    for i in range(1, 4096):
        acc += timed(i)
        if i in (15, 127, 1023, 4095):
            elapsed.append(now() - epoch)
    for i in range(100):
        acc += timed(i)
    samples = [0] * repeats
    for i in range(repeats):
        t = now()
        acc += timed(i)
        samples[i] = now() - t
    peak = int(
        next(
            line.split()[1]
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("VmHWM:")
        )
    )
    checked = np.stack([fn(inputs[i % 32]).copy() for i in range(33)])
    if list(checked.shape) != [33, *meta["output"]] or checked.dtype != np.float32:
        raise RuntimeError("unexpected check tensor")
    checked.tofile("got.bin")
    if order is not None:
        order.tofile("order.bin")
    detail = {}
    if mode == "fixed-python":
        engine = json.loads(fn.__self__.explain())
        if engine["device"] != -1 or not engine["candidate_selected"] or engine["parity_probes"] != 2:
            raise ValueError("expected a checked fused CPU engine")
        detail["engine"] = {k: engine[k] for k in ("candidate_selected", "device", "parity_probes")}
    if mode == "native-python":
        info = json.loads(fn.__self__.explain())
        detail["session"] = {k: info[k] for k in ("selected", "cache", "key", "evidence")}
    print(
        json.dumps(
            dict(
                **detail,
                route=mode,
                prepare_ns=ready - start,
                first_ns=done - ready,
                rss_kib=peak,
                samples=samples,
                checksum=acc,
                elapsed_ns=elapsed,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    if sys.argv[2] in ("ort", "bridge", "native-python", "fixed-python"):
        run(sys.argv[1:])
    else:
        import torch

        with torch.inference_mode():
            run(sys.argv[1:])
