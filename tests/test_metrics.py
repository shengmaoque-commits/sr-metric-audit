import math
import unittest

import numpy as np

from sr_metric_audit.demo import demo_pairs
from sr_metric_audit.metrics import evaluate, psnr, summarize


def image(value, h=15, w=15):
    return np.full((h, w, 3), value, dtype=np.uint8)


class MetricsTest(unittest.TestCase):
    def test_constant_images_one_window(self):
        rgb, full, limited = evaluate(image(15), image(11), [2])
        self.assertEqual(rgb["mse"], 16)
        self.assertEqual(rgb["samples"], 11 * 11 * 3)
        self.assertEqual(full["samples"], 11 * 11)
        self.assertAlmostEqual(rgb["psnr_db"], 20 * math.log10(255 / 4))
        c1 = (0.01 * 255) ** 2
        self.assertAlmostEqual(rgb["ssim"], (2 * 15 * 11 + c1) / (15**2 + 11**2 + c1))
        self.assertAlmostEqual(full["ssim"], rgb["ssim"])
        self.assertAlmostEqual(limited["psnr_db"] - full["psnr_db"], 20 * math.log10(255 / 219))

    def test_rgb_coefficients(self):
        for k, coef in enumerate([0.299, 0.587, 0.114]):
            x = image(0)
            x[:, :, k] = 255
            rgb, full, limited = evaluate(x, image(0), [0])
            self.assertAlmostEqual(rgb["mse"], 255**2 / 3)
            self.assertAlmostEqual(full["mse"], (255 * coef) ** 2)
            self.assertAlmostEqual(limited["mse"], (219 * coef) ** 2)

    def test_rounding_tie_to_even(self):
        x = image(0)
        x[:] = [0, 0, 250]  # Y = 28.5
        _, full, _ = evaluate(x, image(28), [0])
        self.assertLess(full["ssim"], 1)
        self.assertEqual(full["ssim_rounded"], 1)

    def test_inverted_checkerboard(self):
        x = image(0)
        x[(np.indices(x.shape[:2]).sum(axis=0) % 2) == 0] = 255
        for result in evaluate(x, 255 - x, [0]):
            self.assertLess(result["ssim"], -0.99)
            self.assertEqual(result["ssim_rounded_nonneg"], 0)

    def test_crop_ignores_exactly_the_border(self):
        sr = image(50)
        sr[2:-2, 2:-2] = 0
        rows = list(evaluate(sr, image(0), [0, 2]))
        self.assertTrue(math.isfinite(rows[0]["psnr_db"]))
        for row in rows[3:]:
            self.assertEqual(row["psnr_db"], math.inf)
            self.assertEqual(row["psnr_eps_db"], 80)
            self.assertEqual(row["ssim"], 1)

    def test_pooled_psnr_uses_scalar_counts(self):
        a = list(evaluate(image(1), image(0), [0]))
        b = list(evaluate(image(10, 30), image(0, 30), [0]))
        rgb = next(summarize(a + b))
        self.assertEqual(rgb["pooled_mse"], 67)
        self.assertAlmostEqual(rgb["pooled_psnr_db"], psnr(67))
        self.assertAlmostEqual(rgb["mean_psnr_db"], (psnr(1) + psnr(100)) / 2)
        self.assertEqual(rgb["perfect_count"], 0)

    def test_perfect_does_not_disappear_from_mean(self):
        a = list(evaluate(image(0), image(0), [0]))
        b = list(evaluate(image(8), image(0), [0]))
        rgb = next(summarize(a + b))
        self.assertEqual(rgb["mean_psnr_db"], math.inf)
        self.assertAlmostEqual(rgb["pooled_psnr_db"], psnr(32))
        self.assertEqual(rgb["perfect_count"], 1)

    def test_demo_values(self):
        rows = [row for _, x, y in demo_pairs() for row in evaluate(x, y, [0, 4])]
        groups = list(summarize(rows))
        self.assertEqual(len(groups), 6)
        self.assertAlmostEqual(groups[1]["mean_psnr_db"], 28.6069, places=4)
        self.assertAlmostEqual(groups[3]["pooled_psnr_db"], 27.83697, places=5)
        self.assertAlmostEqual(groups[4]["mean_ssim"], 0.982007, places=6)

    def test_invalid_pair(self):
        for x, y, crop in [
            (image(0), image(0, 16), 0),
            (image(0), image(0), 3),
            (image(0), image(0), -1),
            (image(0).astype(float), image(0), 0),
        ]:
            with self.assertRaises(ValueError):
                list(evaluate(x, y, [crop]))
