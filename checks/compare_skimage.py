"""Compare to an independent implementation, including windows across strip boundaries."""

import json
import sys
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from sr_metric_audit.metrics import evaluate


def project(image, row):
    pad = row["crop"]
    h, w = image.shape[:2]
    x = image[pad : h - pad, pad : w - pad].astype(np.float64)
    if row["space"] == "rgb":
        return x
    if row["space"] == "y-limited":
        return 16 + x @ [65.481, 128.553, 24.966] / 255
    return x @ [0.299, 0.587, 0.114]


def check(output=None):
    scores = []
    rng = np.random.default_rng(924)
    for h, w in [(11, 11), (138, 73), (139, 83), (277, 129)]:
        gt = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        cases = {"random": rng.integers(0, 256, gt.shape, dtype=np.uint8), "inverted": 255 - gt}
        for case, sr in cases.items():
            crops = [0] if h == 11 else [0, 3]
            for row in evaluate(sr, gt, crops):
                x, y = project(sr, row), project(gt, row)
                db = peak_signal_noise_ratio(y, x, data_range=255)
                ssim = structural_similarity(
                    y,
                    x,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                    data_range=255,
                    channel_axis=2 if x.ndim == 3 else None,
                )
                scores.append(
                    {
                        **row,
                        "key": f"{case}-{h}x{w}",
                        "skimage_psnr_db": float(db),
                        "skimage_ssim": float(ssim),
                    }
                )
    summary = {
        "comparisons": len(scores),
        "max_abs_psnr_db": max(abs(r["psnr_db"] - r["skimage_psnr_db"]) for r in scores),
        "max_abs_ssim": max(abs(r["ssim"] - r["skimage_ssim"]) for r in scores),
    }
    if output:
        with Path(output).open("x", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": scores}, f, indent=2, allow_nan=False)
    print(summary)
    if len(scores) != 42:
        raise AssertionError("Expected all 42 cases")
    np.testing.assert_allclose([summary["max_abs_psnr_db"], summary["max_abs_ssim"]], 0, atol=1e-10)


if __name__ == "__main__":
    check(*sys.argv[1:])
