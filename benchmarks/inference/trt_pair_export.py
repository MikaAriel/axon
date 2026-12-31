"""Generate public rank-two FP32 ONNX fixtures offline with CUDA hidden.

Supply the optional checkpoint and JPEGs separately, as documented in trt_pair.md.
The bank contains 32 distinct examples. A batch of 32 rotates their order.
"""

import argparse
import hashlib
import json
from pathlib import Path

PINS = {
    "resnet18-f37072fd.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "dog.jpg": "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a",
    "dog2.jpg": "91c383f13fe7baf1c5306def5f50cc5bb0241e64065c081ad57671d33c503891",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resnet(path):
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.transforms.functional import crop

    for name, expected in PINS.items():
        if digest(path / name) != expected:
            raise ValueError(f"unexpected {name} digest")
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    net = resnet18(weights=None)
    net.load_state_dict(
        torch.load(path / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
    )
    xs = []
    for file in ("dog.jpg", "dog2.jpg"):
        with Image.open(path / file) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            for i in range(16):
                x, y = (i % 4) * w // 32, (i // 4) * h // 32
                xs.append(transform(crop(rgb, y, x, h - h // 8, w - w // 8)).flatten())
    return torch.nn.Sequential(torch.nn.Unflatten(1, (3, 224, 224)), net).eval(), torch.stack(xs)


def export(root, tag, net, bank, batch):
    import onnx
    import torch

    directory = root / tag
    directory.mkdir()
    if bank.ndim != 2 or len(bank) != 32 or len(set(map(bytes, bank.numpy()))) != 32:
        raise ValueError("expected 32 distinct FP32 rows")
    example = bank[:batch].contiguous()
    model = directory / "model.onnx"
    with torch.no_grad():
        y = torch.cat([net(x) for x in bank.split(batch)]).contiguous()
        if y.ndim != 2 or len(y) != 32 or not torch.isfinite(y).all():
            raise ValueError("invalid reference")
        torch.onnx.export(
            net,
            (example,),
            str(model),
            input_names=["x"],
            output_names=["y"],
            opset_version=17,
            dynamo=False,
        )
    onnx.checker.check_model(str(model))
    bank.numpy().astype("<f4").tofile(directory / "x.f32")
    y.numpy().astype("<f4").tofile(directory / "y.f32")
    record = dict(
        case=tag,
        batch=batch,
        rows=32,
        inputs=bank.shape[1],
        outputs=y.shape[1],
        torch=str(torch.__version__),
        onnx=onnx.__version__,
        pins={} if tag == "mlp" else PINS,
        files={k: digest(directory / k) for k in ("model.onnx", "x.f32", "y.f32")},
    )
    (directory / "fixture.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resnet-assets", type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(983)
    args.directory.mkdir(parents=True, exist_ok=True)
    net = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32)).eval()
    export(args.directory, "mlp", net, torch.randn(32, 32), 6)
    if args.resnet_assets:
        net, bank = resnet(args.resnet_assets)
        for n in (1, 32):
            export(args.directory, f"resnet18-b{n}", net, bank, n)


if __name__ == "__main__":
    main()
