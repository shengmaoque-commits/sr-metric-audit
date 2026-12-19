"""Float64 PSNR and valid-window SSIM. Inputs are decoded 8-bit RGB pairs."""

import math
from collections import defaultdict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PEAK = 255.0
EPS = 1e-8
CHANNELS = ("rgb", "y-full", "y-limited")
LUMA = np.array([299, 587, 114], dtype=np.int32)
KERNEL = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
KERNEL /= KERNEL.sum()
C1, C2 = (0.01 * PEAK) ** 2, (0.03 * PEAK) ** 2


def psnr(mse, eps=0.0):
    normalized = mse / PEAK**2 + eps
    return math.inf if normalized == 0 else -10 * math.log10(normalized)


def _blur(plane):
    """Separable Gaussian with no padding or copies of the moving windows."""
    for axis in (1, 0):
        windows = sliding_window_view(plane, len(KERNEL), axis=axis)
        plane = np.einsum("ijk,k->ij", windows, KERNEL)
    return plane


def _ssim_maps(x, y):
    mx, my = _blur(x), _blur(y)
    covariance = _blur(x * y) - mx * my
    variance = _blur(x * x + y * y) - mx * mx - my * my
    luminance = (2 * mx * my + C1) / (mx * mx + my * my + C1)
    cs = (2 * covariance + C2) / (variance + C2)
    return luminance * cs, luminance * np.maximum(cs, 0.0)


def _ssim(x, y):
    if np.array_equal(x, y):
        return 1.0, 1.0
    # Each strip owns disjoint window origins. Ten extra rows supply context.
    total = clipped = 0.0
    for start in range(0, len(x) - 10, 128):
        rows = slice(start, start + 128 + 10)
        raw, nonnegative = _ssim_maps(x[rows], y[rows])
        total += raw.sum()
        clipped += nonnegative.sum()
    count = (x.shape[0] - 10) * (x.shape[1] - 10)
    return float(total / count), float(clipped / count)


def _planes(image, space):
    if space == "rgb":
        for channel in range(3):
            yield image[:, :, channel].astype(np.float64)
    else:
        # Sum integer coefficients first so half-way rounding is reproducible.
        weighted = image @ LUMA
        if space == "y-limited":
            yield 16.0 + (219.0 * weighted) / 255000.0
        else:
            yield weighted / 1000.0


def evaluate(sr, gt, crops):
    """Yield one measurement per crop and color space for a matched pair."""
    if sr.shape != gt.shape or sr.ndim != 3 or sr.shape[-1] != 3:
        raise ValueError(f"Expected matched RGB shapes, got {sr.shape} and {gt.shape}")
    if sr.dtype != np.uint8 or gt.dtype != np.uint8:
        raise ValueError("Expected uint8 arrays")
    height, width = sr.shape[:2]
    for border in crops:
        if border < 0 or min(height, width) - 2 * border < 11:
            raise ValueError(f"{width}x{height} needs at least 11x11 after crop {border}")
        inside = np.s_[border : height - border, border : width - border]
        for space in CHANNELS:
            sse = 0.0
            count = 0
            scores = []
            for x, y in zip(_planes(sr[inside], space), _planes(gt[inside], space)):
                sse += float(np.sum((x - y) ** 2))
                count += x.size
                raw, clipped = _ssim(x, y)
                rounded = (raw, clipped) if space == "rgb" else _ssim(np.rint(x), np.rint(y))
                scores.append((raw, *rounded))
            mse = sse / count
            raw, rounded, nonnegative = np.mean(scores, axis=0).tolist()
            yield {
                "crop": border,
                "space": space,
                "width": width - 2 * border,
                "height": height - 2 * border,
                "samples": count,
                "sse": sse,
                "mse": mse,
                "psnr_db": psnr(mse),
                "psnr_eps_db": psnr(mse, EPS),
                "ssim": raw,
                "ssim_rounded": rounded,
                "ssim_rounded_nonneg": nonnegative,
            }


def summarize(rows):
    """Keep the mean of image PSNRs separate from PSNR of the pooled MSE."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["crop"], row["space"]].append(row)
    for (crop, space), group in groups.items():
        count = sum(r["samples"] for r in group)
        sse = math.fsum(r["sse"] for r in group)
        means = {
            "mean_" + k: math.fsum(r[k] for r in group) / len(group)
            for k in ("psnr_db", "psnr_eps_db", "ssim", "ssim_rounded", "ssim_rounded_nonneg")
        }
        yield dict(
            crop=crop,
            space=space,
            images=len(group),
            perfect_count=sum(r["sse"] == 0 for r in group),
            samples=count,
            sse=sse,
            pooled_mse=sse / count,
            pooled_psnr_db=psnr(sse / count),
            **means,
        )
