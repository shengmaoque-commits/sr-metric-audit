# SR Metric Audit

[![Tests](https://github.com/shengmaoque-commits/sr-metric-audit/actions/workflows/test.yml/badge.svg)](https://github.com/shengmaoque-commits/sr-metric-audit/actions/workflows/test.yml)
[中文说明](README.zh-CN.md) · [Example report](examples/demo/report.md) · [Per-image scores](examples/demo/per_image.csv)

**Why did PSNR move by 1.32 dB on the same images?**

One possible explanation is the range of the Y channel. Take an RGB image pair, compute full-range luma, then scale both images to the 16–235 range. The offset cancels and each error shrinks by 219/255. If both evaluations keep a peak of 255, unrounded, finite PSNR increases by `20 log10(255 / 219) ≈ 1.322 dB`. The model outputs never changed.

This CPU tool runs a set of controlled comparisons on two local folders. It helps answer the kinds of questions raised in [SeeSR #60](https://github.com/cswry/SeeSR/issues/60) about cross-library scores and [DRCT #38](https://github.com/ming053l/DRCT/issues/38) about per-image averages. It requires Python 3.9+, NumPy and Pillow. No model downloads or network access during evaluation.

## Try it in a minute

```sh
python -m pip install git+https://github.com/shengmaoque-commits/sr-metric-audit.git
python -m sr_metric_audit --demo --out demo-report
```

The demo generates two synthetic pairs in memory. The larger image has stronger interior noise. Both have a four-pixel edge artifact. These are measured demo results, rounded for display.

| Crop per side | Space | Mean PSNR (dB) | Pooled PSNR (dB) | Mean SSIM |
| ---: | :--- | ---: | ---: | ---: |
| 0 | RGB | 25.4497 | 25.1166 | 0.662703 |
| 0 | Y full | 28.6069 | 29.2463 | 0.947640 |
| 0 | Y limited | 29.9288 | 30.5683 | 0.955599 |
| 4 | RGB | 33.0793 | 27.8370 | 0.693897 |
| 4 | Y full | 48.2683 | 43.0260 | 0.982007 |
| 4 | Y limited | 49.5902 | 44.3479 | 0.985160 |

**Read down** to isolate color range or cropping. **Read across** to see how pooling affects the same pair set. After cropping, the larger, noisier image has more influence on pooled PSNR. That single choice accounts for a 5.24 dB gap in this example.

## Run on your images

```sh
sr-metric-audit --sr results --gt references --sr-suffix _x4 --crop 0 4 --out audit-report
```

This pairs `results/scene/a_x4.png` with `references/scene/a.png`. Omit `--sr-suffix` for matching stems. Use `--gt-suffix` if reference names also have a suffix. Matching uses case-sensitive relative paths without the extension. A specified suffix must appear on every corresponding file. Input folders can contain nested subfolders.

- Supply aligned 8-bit grayscale or RGB PNG/JPEG files. Grayscale is replicated to RGB. Images are evaluated in stored orientation, without ICC transforms, EXIF rotation or resizing. Use lossless PNG when possible.
- Duplicates, missing counterparts, size mismatches, transparency and 16-bit PNGs cause an error. Every crop must leave at least 11×11 pixels. The default real-image crop is 0.
- Use a fresh output directory. A failed run leaves no partial report. The program never writes to image files.

| Output | Contents |
| :--- | :--- |
| [report.md](examples/demo/report.md) | Side-by-side scores, differences and reading guide |
| [per_image.csv](examples/demo/per_image.csv) | One row per pair, crop and color space, including dimensions, error sums, sample counts and all scores. Folder runs also include relative filenames and SHA-256 digests. |
| [summary.json](examples/demo/summary.json) | Machine-readable protocol, dependency versions, counts and full-precision group results |

Review filenames and hashes before sharing reports. No images are included.

## What each switch measures

- **Color** uses RGB, `Y = 0.299R + 0.587G + 0.114B` or `16 + 219Y/255`. All three use peak 255. This choice isolates the effect of scaling. Changing the peak as well changes the result.
- **Mean PSNR** averages per-image decibels. **Pooled PSNR** computes `10 log10(255² × total samples / total squared error)`. RGB counts three samples per pixel. A perfect match has infinite PSNR and makes the image mean infinite. The report preserves it as `inf`, counts it and separately shows the effect of adding `1e-8` to each normalized MSE before the logarithm.
- **SSIM** uses float64, valid 11×11 Gaussian windows, sigma 1.5, population covariance, K1 0.01 and K2 0.03. Each image has equal weight after window and channel averaging. The next two columns first round inputs to nearest integer with ties to even, then additionally clip negative local contrast-structure values to zero. The raw column retains negative values. There is no pre-downsampling.

Match the benchmark's settings before comparing models. Libraries can also differ in decoding, float precision, downsampling and padding. The table isolates specific choices and cannot infer a paper's exact settings from a single score.

## Reproduce the checks

From a checkout, run the following commands. scikit-image is only needed for the independent comparison.

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m pip install scikit-image
python checks/compare_skimage.py
```

The independent check covers 42 combinations including odd sizes and windows that cross processing strips. For an optional second check, run `python checks/compare_basicsr.py reference.json` in an environment with working BasicSR. It saves per-case values and maximum absolute errors. The [BasicSR NumPy functions](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/metrics/psnr_ssim.py) were checked on 24 synthetic cases with RGB and limited Y at crops 0 and 4. The maximum absolute differences were below 5×10⁻⁷ dB and 5×10⁻⁸ SSIM. This bound describes those cases only.

## Contributing

Reproducible discrepancies are welcome. Include the evaluation command, library version, protocol and a small synthetic pair or generator. Avoid uploading restricted benchmark images. See the [MIT license](LICENSE).
