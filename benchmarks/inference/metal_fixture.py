"""Public static FP32 fixture writer. Never pass an untrusted model package."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

import torch

from compare import SEED, model

SHAPES = [("mlp", 8, 64), ("mlp", 1, 256), ("attention", 32, 64)]
COUNT = 32


def classifier():
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(folder, kind, net, inputs):
    from axon_export import export

    folder.mkdir(exist_ok=True, parents=True)
    net.eval()
    with torch.no_grad():
        reference = torch.stack([net(t) for t in inputs])
    if len(inputs) != COUNT or not torch.isfinite(reference).all():
        raise ValueError("invalid reference bank")
    torch.save(net.state_dict(), folder / "weights.pt")
    inputs.numpy().tofile(folder / "x.bin")
    reference.numpy().tofile(folder / "y.bin")
    x = inputs[0].clone()
    start = now()
    export(torch.export.export(net, (x,)), folder / "model.axir")
    export_ns = now() - start
    start = now()
    torch.onnx.export(
        net,
        (x,),
        folder / "model.onnx",
        input_names=["x"],
        output_names=["y"],
        opset_version=17,
        dynamo=False,
    )
    meta = dict(
        workload=kind,
        seed=SEED,
        count=COUNT,
        shape=list(x.shape),
        output=list(reference.shape[1:]),
        axir_export_ns=export_ns,
        onnx_export_ns=now() - start,
        hashes={
            f: digest(folder / f) for f in ["x.bin", "y.bin", "weights.pt", "model.axir", "model.onnx"]
        },
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(folder.name, meta["shape"], meta["hashes"]["model.axir"], flush=True)


def mnist(root, data, download):
    # One independent CUDA fit for the classifier. The dataset and weights stay local.
    from inference_warp import idle
    from torchvision.datasets import MNIST

    train = MNIST(data, train=True, download=download)
    test = MNIST(data, train=False, download=download)
    idle()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from train_input import guard

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = classifier().cuda()
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    x = train.data.reshape(-1, 784).float().div_(255).cuda()
    y = train.targets.cuda()
    for _ in range(2):
        for step, idx in enumerate(torch.randperm(len(x)).split(256)):
            if step % 32 == 0:
                guard()
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
    net.cpu().eval()
    test_x = test.data.reshape(-1, 784).float().div_(255)
    with torch.no_grad():
        correct = (net(test_x).argmax(1) == test.targets).sum().item()
    print("MNIST reference", correct, len(test_x), flush=True)
    for n in (1, 32, 128):
        folder = root / f"mnist-{n}"
        write(folder, "mnist", net, test_x[: n * COUNT].reshape(COUNT, n, 784))
        (folder / "quality.json").write_text(
            json.dumps(dict(test_correct=correct, test_count=len(test_x)))
        )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("root", type=Path)
    cmd.add_argument("--mnist", type=Path, help="CUDA fit on a local TorchVision MNIST dataset")
    cmd.add_argument("--download", action="store_true")
    args = cmd.parse_args()
    torch.set_num_threads(1)
    if args.mnist:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        mnist(args.root, args.mnist, args.download)
    else:
        for kind, n, w in SHAPES:
            torch.manual_seed(SEED)
            net = model(w, kind)
            if kind == "mlp":
                with torch.no_grad():
                    net.norm.weight.uniform_(0.5, 1.5)
                    net.norm.bias.uniform_(-0.25, 0.25)
            write(args.root / f"{kind}-{n}-{w}", kind, net, torch.randn(COUNT, n, w))
