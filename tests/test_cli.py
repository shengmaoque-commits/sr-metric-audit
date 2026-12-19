import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from sr_metric_audit.__main__ import main
from sr_metric_audit.pairs import paired_images


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.sr, self.gt, self.out = root / "sr", root / "gt", root / "report"
        self.sr.mkdir()
        self.gt.mkdir()
        self.args = ["--sr", str(self.sr), "--gt", str(self.gt)]

    def cli(self, *args, fail=False):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            argv = [*args, "--out", str(self.out)]
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    main(argv)
                self.assertEqual(exc.exception.code, 2)
            else:
                main(argv)
        return output.getvalue()

    def test_relative_names_suffixes_and_outputs(self):
        for folder, filename in [(self.sr, "a_x4.png"), (self.gt, "a_GT.jpg")]:
            (folder / "子目录").mkdir()
            Image.new("L", (23, 29), 97).save(folder / "子目录" / filename)
        self.cli(*self.args, "--sr-suffix", "_x4", "--gt-suffix", "_GT", "--crop", "0", "4")
        with (self.out / "per_image.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["key"], "./子目录/a")
        self.assertEqual(rows[-1]["width"], "15")
        self.assertEqual(len(rows[0]["sr_sha256"]), 64)
        self.assertEqual(rows[0]["psnr_db"], "inf")
        data = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["results"][0]["mean_psnr_db"], "inf")
        self.assertEqual(data["results"][0]["perfect_count"], 1)
        self.assertEqual(data["protocol"]["crop_pixels_each_side"], [0, 4])
        self.assertTrue((self.out / "report.md").is_file())

    def test_demo_and_no_overwrite(self):
        self.assertIn("synthetic demo", self.cli("--demo"))
        original = (self.out / "summary.json").read_bytes()
        self.assertIn("already exists", self.cli("--demo", "--crop", "1", fail=True))
        self.assertEqual((self.out / "summary.json").read_bytes(), original)

    def test_duplicate_stem(self):
        for name in ["same.png", "same.jpg"]:
            Image.new("RGB", (16, 16)).save(self.sr / name)
        self.assertIn("Duplicate key", self.cli(*self.args, fail=True))

    def test_missing_and_extra_do_not_pair_by_order(self):
        Image.new("RGB", (23, 23)).save(self.sr / "a.png")
        Image.new("RGB", (23, 23)).save(self.gt / "b.png")
        self.assertIn("Missing SR (1)", self.cli(*self.args, fail=True))
        self.assertFalse(self.out.exists())

    def test_dimension_mismatch_leaves_no_partial_report(self):
        for folder in [self.gt, self.sr]:
            Image.new("RGB", (23, 23)).save(folder / "a.png")
            w = 21 if folder == self.sr else 22
            Image.new("RGB", (w, 23)).save(folder / "b.png")
        self.assertIn("matched RGB shapes", self.cli(*self.args, fail=True))
        self.assertFalse(self.out.exists())

    def test_16bit_disallowed(self):
        Image.fromarray(np.zeros((23, 23), dtype=np.uint16)).save(self.sr / "a.png")
        Image.new("RGB", (23, 23)).save(self.gt / "a.png")
        self.assertIn("8-bit PNG", self.cli(*self.args, fail=True))

    def test_disallow_transparency(self):
        Image.new("RGBA", (23, 23)).save(self.sr / "a.png")
        Image.new("RGB", (23, 23)).save(self.gt / "a.png")
        self.assertIn("opaque", self.cli(*self.args, fail=True))

    def test_missing_suffix(self):
        Image.new("RGB", (20, 20)).save(self.sr / "a.png")
        with self.assertRaisesRegex(ValueError, "_x4"):
            list(paired_images(self.sr, self.gt, "_x4"))

    def test_invalid_args(self):
        for args in [
            [],
            self.args,
            ["--demo", "--crop", "4", "4"],
            ["--demo", "--crop", "-1"],
            ["--demo", *self.args],
        ]:
            self.cli(*args, fail=True)
            self.assertFalse(self.out.exists())
