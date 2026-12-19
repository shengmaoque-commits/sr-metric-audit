"""Export raw measurements and a short interpretation without copying images."""

import csv
import json
import math
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PIL

from .metrics import EPS, PEAK, evaluate, summarize


def _version():
    try:
        return version("sr-metric-audit")
    except PackageNotFoundError:
        return "source"


def protocol(crops, demo, sr_suffix, gt_suffix):
    return {
        "schema_version": 1,
        "versions": {
            "sr-metric-audit": _version(),
            "numpy": np.__version__,
            "Pillow": PIL.__version__,
        },
        "source": "synthetic demo" if demo else "saved images",
        "sr_suffix": sr_suffix,
        "gt_suffix": gt_suffix,
        "crop_pixels_each_side": crops,
        "input": "uint8 RGB, grayscale replicated, no resizing, EXIF rotation or ICC conversion",
        "spaces": {
            "rgb": "3 channels",
            "y-full": "(299 R + 587 G + 114 B) / 1000",
            "y-limited": "16 + (219 / 255) * y-full",
        },
        "precision": "float64 metrics",
        "peak": PEAK,
        "psnr": {
            "per_image": "-10 log10(MSE / peak^2)",
            "epsilon_variant": "add epsilon to normalized per-image MSE before log10",
            "epsilon": EPS,
            "pooled_mse": "sum(sse) / sum(samples), counting color channels",
            "perfect": "inf (string in JSON), included in the image mean",
        },
        "ssim": {
            "window": "11x11 Gaussian, sigma=1.5, valid, population covariance, K1=0.01, K2=0.03",
            "aggregation": "mean over windows, then channels, then images",
            "rounded": "round inputs to nearest integer with ties to even",
            "rounded_nonneg": "rounded inputs, clamp local contrast-structure at zero",
        },
    }


def render(groups, source):
    lines = [
        "# SR metric audit",
        "",
        f"Source: {source}. Matched pairs: {groups[0]['images']}. All rows use peak 255.",
        "",
        "| Crop | Space | Mean dB | Pooled dB | Mean dB + eps | Perfect | SSIM | Rounded | Rounded + clip |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in groups:
        lines.append(
            "| {crop} | {space} | {mean_psnr_db:.4f} | {pooled_psnr_db:.4f} | "
            "{mean_psnr_eps_db:.4f} | {perfect_count} | {mean_ssim:.6f} | "
            "{mean_ssim_rounded:.6f} | {mean_ssim_rounded_nonneg:.6f} |".format(**row)
        )
    lines += ["", "## How much did the choices change the result?", ""]
    baseline = {}
    for r in groups:
        space, crop = r["space"], r["crop"]
        ref = baseline.setdefault(space, r)
        mean = r["mean_psnr_db"]
        pooled = r["pooled_psnr_db"]
        if math.isinf(mean):
            lines.append(
                f"- {space}, crop {crop}: {r['perfect_count']} perfect pair(s) make the "
                f"image mean infinite. Pooled PSNR is {pooled:.4f} dB."
            )
        else:
            gap = f"pooling changes PSNR by {pooled - mean:+.4f} dB."
            if r is not ref and math.isfinite(ref["mean_psnr_db"]):
                delta = mean - ref["mean_psnr_db"]
                gap += f" Mean PSNR changes by {delta:+.4f} dB vs crop {ref['crop']}."
            lines.append(f"- {space}, crop {crop}: {gap}")
    lines += [
        "",
        "## Reading the columns",
        "",
        "- Mean dB gives each image equal weight. Pooled dB aggregates squared errors over all samples.",
        "- The eps column adds 1e-8 to normalized MSE before the logarithm. Perfect images score 80 dB there.",
        (
            "- Full and limited Y differ by scale and offset. With peak 255 and no rounding or epsilon, "
            "limited Y raises finite PSNR by about 1.322 dB."
        ),
        (
            "- SSIM uses floating inputs. Rounded uses integer inputs. The last column also clamps "
            "each local contrast-structure term at zero before averaging."
        ),
        "- Compare rows with one setting changed at a time. Use the benchmark specification to select a protocol.",
        "",
        "See [per-image scores](per_image.csv) and [protocol and totals](summary.json).",
    ]
    return "\n".join(lines) + "\n"


def run(pairs, out: Path, crops, *, demo=False, sr_suffix="", gt_suffix=""):
    if os.path.lexists(out):
        raise FileExistsError(f"Output already exists: {out}. Choose a new directory")
    rows = []
    for info, sr, gt in pairs:
        try:
            rows.extend({**info, **result} for result in evaluate(sr, gt, crops))
        except ValueError as exc:
            raise ValueError(f"{info['key']}: {exc}") from exc
    if not rows:
        raise ValueError("Expected at least one pair and one crop")
    groups = list(summarize(rows))
    settings = protocol(crops, demo, sr_suffix, gt_suffix)
    markdown = render(groups, settings["source"])
    safe = [{k: ("inf" if v == math.inf else v) for k, v in row.items()} for row in groups]
    data = json.dumps({"protocol": settings, "results": safe}, indent=2, allow_nan=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        folder = Path(stage) / "report"
        folder.mkdir()
        with (folder / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (folder / "summary.json").write_text(data + "\n", encoding="utf-8")
        (folder / "report.md").write_text(markdown, encoding="utf-8")
        if os.path.lexists(out):
            raise FileExistsError(f"Output already exists: {out}")
        folder.rename(out)
    return markdown
