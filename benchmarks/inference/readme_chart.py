"""Render the README comparison from verified FP32 inference measurements."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "docs/assets/readme/pytorch.svg"
CASES = (
    ("binding", "MLP 8×64", "CPU · 1T", "eager", "fixed-python"),
    ("blocked", "Attention 32×64", "CPU · 1T", "eager", "vectorized"),
    ("panels32", "MNIST B32", "CPU · 1T", "eager", "panel32"),
    ("parallel32", "MNIST B32", "CPU · 4T", "eager", "panel32"),
    ("panels128", "MNIST B128", "CPU · 1T", "eager", "panel32"),
    ("parallel128", "MNIST B128", "CPU · 4T", "eager", "panel32"),
    ("pro-attention", "Attention 32×64", "RTX PRO 4000", "graph", "dense-replay"),
    ("a4000-attention", "Attention 32×64", "RTX A4000", "graph", "dense-replay"),
)


def render():
    with (HERE / "kernel-results/inference.csv").open(encoding="utf-8", newline="") as source:
        rows = {(r["test"], r["mode"]): r for r in csv.DictReader(source)}
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 438" role="img" aria-labelledby="title desc">
<title id="title">AXON inference speedup over PyTorch</title>
<desc id="desc">PyTorch latency divided by AXON latency. Both axes start at zero.
The dashed line marks equal latency. CPU uses eager and GPU uses CUDA Graph.</desc>
<rect width="1024" height="438" rx="16" fill="#101c31"/>
<g font-family="Arial, Helvetica, sans-serif" font-size="17" fill="#f2f6ff">
<text x="24" y="36" font-size="22" font-weight="bold">FP32 inference</text>
<text x="1000" y="35" text-anchor="end" fill="#cfdbec">PyTorch latency ÷ AXON latency</text>
<path d="M24 54H1000 M24 340H1000" stroke="#42506a"/>
<path d="M24 126H1000 M24 168H1000 M24 210H1000 M24 252H1000 M24 294H1000 M24 386H1000" stroke="#253550"/>
<g font-weight="bold">
<text x="24" y="81">Model</text>
<text x="194" y="81">Device</text>
<text x="348" y="81" text-anchor="middle" fill="#6ce4d4">p50</text>
<text x="686" y="81" text-anchor="middle" fill="#ffcf7b">p99</text>
</g>''']
    for x in (348, 686):
        for tick in (1, 2, 4, 6):
            pos = x + tick * 40
            color = "#e1e9f6" if tick == 1 else "#a5b7d1"
            dash = ' stroke-dasharray="3 4"' if tick == 1 else ' stroke-opacity=".2"'
            svg.append(f'<text x="{pos}" y="81" text-anchor="middle" fill="{color}" font-size="14">{tick}×</text>')
            svg.append(f'<path d="M{pos} 92V417" stroke="{color}"{dash}/>')
    for i, (case, model, device, baseline, target) in enumerate(CASES):
        y = 105 + i * 42 + (8 if i >= 6 else 0)
        svg.append(f'<text x="24" y="{y+6}">{model}</text>')
        svg.append(f'<text x="194" y="{y+6}" fill="#bdcce3">{device}</text>')
        for key, x, color in (("p50_us", 348, "#6ce4d4"), ("p99_us", 686, "#ffcf7b")):
            ratio = Decimal(rows[case, baseline][key]) / Decimal(rows[case, target][key])
            if not 0 < ratio <= 6:
                raise ValueError(f"{case} {key} outside chart scale")
            value = ratio.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            svg.append(f'<rect x="{x}" y="{y-7}" width="{ratio*40:.3f}" height="14" rx="3" fill="{color}"/>')
            svg.append(f'<text x="{x+313}" y="{y+6}" font-weight="bold" text-anchor="end">{value}×</text>')
    return "\n".join(svg) + "\n</g>\n</svg>\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the committed chart without writing")
    args = parser.parse_args()
    result = render()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != result:
            raise SystemExit("Run readme_chart.py to refresh the chart")
    else:
        OUTPUT.write_text(result, encoding="utf-8")
