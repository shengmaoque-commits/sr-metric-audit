"""Optional check for an environment with BasicSR, OpenCV and PyTorch installed."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim

from sr_metric_audit.demo import demo_pairs
from sr_metric_audit.metrics import evaluate


def cases():
    yield from demo_pairs()
    rng = np.random.default_rng(42)
    for h, w in [(19, 19), (139, 75), (313, 103)]:
        gt = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        sr = rng.integers(0, 256, size=gt.shape, dtype=np.uint8)
        yield {"key": f"random-{h}x{w}"}, sr, gt
    yield {"key": "inverted"}, 255 - gt, gt


def main(output):
    scores = []
    for info, sr, gt in cases():
        bgr = sr[..., ::-1], gt[..., ::-1]
        for row in evaluate(sr, gt, [0, 4]):
            if row["space"] == "y-full":
                continue
            kwargs = {"crop_border": row["crop"], "test_y_channel": row["space"] == "y-limited"}
            ref_db = float(calculate_psnr(*bgr, **kwargs))
            ref_ssim = float(calculate_ssim(*bgr, **kwargs))
            scores.append(dict(**info, **row, basicsr_psnr_db=ref_db, basicsr_ssim=ref_ssim))
    summary = {
        "comparisons": len(scores),
        "max_abs_psnr_db": max(abs(r["psnr_db"] - r["basicsr_psnr_db"]) for r in scores),
        "max_abs_ssim": max(abs(r["ssim"] - r["basicsr_ssim"]) for r in scores),
    }
    with Path(output).open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": scores}, f, indent=2, allow_nan=False)
    print(summary)
    for r in scores:
        if not (
            math.isclose(r["psnr_db"], r["basicsr_psnr_db"], abs_tol=1e-4, rel_tol=0)
            and math.isclose(r["ssim"], r["basicsr_ssim"], abs_tol=1e-6, rel_tol=0)
        ):
            raise SystemExit(f"Reference mismatch: {r}")


if __name__ == "__main__":
    main(sys.argv[1])
