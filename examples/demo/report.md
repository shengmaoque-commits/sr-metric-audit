# SR metric audit

Source: synthetic demo. Matched pairs: 2. All rows use peak 255.

| Crop | Space | Mean dB | Pooled dB | Mean dB + eps | Perfect | SSIM | Rounded | Rounded + clip |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | rgb | 25.4497 | 25.1166 | 25.4497 | 0 | 0.662703 | 0.662703 | 0.662703 |
| 0 | y-full | 28.6069 | 29.2463 | 28.6069 | 0 | 0.947640 | 0.946230 | 0.946230 |
| 0 | y-limited | 29.9288 | 30.5683 | 29.9288 | 0 | 0.955599 | 0.954104 | 0.954104 |
| 4 | rgb | 33.0793 | 27.8370 | 33.0791 | 0 | 0.693897 | 0.693897 | 0.693897 |
| 4 | y-full | 48.2683 | 43.0260 | 48.2621 | 0 | 0.982007 | 0.980480 | 0.980480 |
| 4 | y-limited | 49.5902 | 44.3479 | 49.5819 | 0 | 0.985160 | 0.983555 | 0.983555 |

## How much did the choices change the result?

- rgb, crop 0: pooling changes PSNR by -0.3331 dB.
- y-full, crop 0: pooling changes PSNR by +0.6394 dB.
- y-limited, crop 0: pooling changes PSNR by +0.6394 dB.
- rgb, crop 4: pooling changes PSNR by -5.2423 dB. Mean PSNR changes by +7.6296 dB vs crop 0.
- y-full, crop 4: pooling changes PSNR by -5.2423 dB. Mean PSNR changes by +19.6614 dB vs crop 0.
- y-limited, crop 4: pooling changes PSNR by -5.2423 dB. Mean PSNR changes by +19.6614 dB vs crop 0.

## Reading the columns

- Mean dB gives each image equal weight. Pooled dB aggregates squared errors over all samples.
- The eps column adds 1e-8 to normalized MSE before the logarithm. Perfect images score 80 dB there.
- Full and limited Y differ by scale and offset. With peak 255 and no rounding or epsilon, limited Y raises finite PSNR by about 1.322 dB.
- SSIM uses floating inputs. Rounded uses integer inputs. The last column also clamps each local contrast-structure term at zero before averaging.
- Compare rows with one setting changed at a time. Use the benchmark specification to select a protocol.

See [per-image scores](per_image.csv) and [protocol and totals](summary.json).
