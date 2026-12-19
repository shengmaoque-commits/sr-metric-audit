# SR Metric Audit · 超分辨率评测核对工具

[English](README.md) · [示例报告](examples/demo/report.md) · [逐图数据](examples/demo/per_image.csv) · [汇总与评测设置](examples/demo/summary.json)

**模型和结果图都没变，为什么 PSNR 能相差 1.32 dB？**

先检查两个脚本如何计算亮度 Y。如果一边用全范围 Y，另一边用有限范围 Y，后者会把两张图的亮度误差都缩放到原来的 219/255。在峰值都取 255、没有取整、没有加 epsilon 的条件下，有限范围 Y 的有限 PSNR 就会高出 `20 log10(255/219) ≈ 1.322 dB`。

[SeeSR 的讨论](https://github.com/cswry/SeeSR/issues/60)涉及同一批图片换库后分数不同，[DRCT 的讨论](https://github.com/ming053l/DRCT/issues/38)涉及如何查看每张图的分数、如何求整个测试集的平均值。这个工具把这些设置拆开比较，适合在重跑推理之前先核对评测流程。

## 一分钟试跑

需要 Python 3.9 或更高版本。下面的安装命令需要 Git。也可以下载仓库 ZIP，解压后在项目根目录执行 `python -m pip install .`。评测阶段只需要 CPU、NumPy 和 Pillow，可离线运行。

```powershell
python -m pip install git+https://github.com/shengmaoque-commits/sr-metric-audit.git
python -m sr_metric_audit --demo --out demo-report
```

示例在内存中构造一大一小两组图像。大图内部噪声更强，两组图的四周都有 4 像素宽的边缘误差。下面是示例实测数值，不能当作模型在公开数据集上的表现。

| 每边裁去像素 | 颜色 | 逐图平均 PSNR (dB) | 合并误差 PSNR (dB) | 逐图平均 SSIM |
| ---: | :--- | ---: | ---: | ---: |
| 0 | RGB | 25.4497 | 25.1166 | 0.662703 |
| 0 | 全范围 Y | 28.6069 | 29.2463 | 0.947640 |
| 0 | 有限范围 Y | 29.9288 | 30.5683 | 0.955599 |
| 4 | RGB | 33.0793 | 27.8370 | 0.693897 |
| 4 | 全范围 Y | 48.2683 | 43.0260 | 0.982007 |
| 4 | 有限范围 Y | 49.5902 | 44.3479 | 0.985160 |

只看裁边 4 的 RGB 这一行，两种汇总方式相差约 5.24 dB。合并误差时，像素多且噪声强的大图对结果影响更大。比较论文或模型时，请先根据基准要求确定口径。

## 在自己的图片上运行

```powershell
python -m sr_metric_audit --sr results --gt references --sr-suffix _x4 --crop 0 4 --out audit-report
```

- 上面的例子会把 `results/scene/a_x4.png` 和 `references/scene/a.png` 配成一对。若文件同名，去掉 `--sr-suffix _x4`。参考图也可以通过 `--gt-suffix` 指定后缀。相对目录和去掉后缀、扩展名的文件名区分大小写。
- `--crop 0 4` 表示同时评测不裁边和每边裁 4 像素。省略时，真实文件夹默认不裁边。每种裁法都要至少剩下 11×11 像素。
- 请使用已对齐的 8 位 RGB 或灰度 PNG/JPEG，推荐无损 PNG。灰度复制为三通道。按存储方向解码，不自动旋转、调整尺寸或做 ICC 转换。重名、漏配、尺寸不同、透明图及 16 位 PNG 会报错。
- 输出目录必须是新目录。工具不改原图。报告中有相对文件名和文件哈希，对外分享前请检查。

## 如何读报告

`report.md` 把不同设置并列展示，`per_image.csv` 保存每对图在每种设置下的尺寸、样本数、误差平方和、均方误差及各项指标。`summary.json` 保存整组指标、协议和依赖版本。

| 字段 | 算法 |
| :--- | :--- |
| `rgb`、`y-full`、`y-limited` | RGB 三通道、`Y = 0.299R + 0.587G + 0.114B`、`16 + 219Y/255`。峰值统一取 255。 |
| Mean dB | 每张图先算 PSNR，再取算术平均。完全一致的图计为 `inf`，会使平均值也成为 `inf`，另记录数量。 |
| Pooled dB | 全部误差平方和除以全部标量样本数，再把这个 MSE 转成 PSNR。RGB 每像素算三个样本。 |
| Mean dB + eps | 逐图归一化 MSE 加 `1e-8` 后计算 PSNR 再平均。完全一致的图按 80 dB 计。 |
| SSIM | 双精度，11×11 高斯窗口，σ=1.5，总体协方差，K1=0.01、K2=0.03。只取完整窗口，不预降采样。先平均窗口和通道，再逐图等权平均。 |
| Rounded、Rounded + clip | 前者把输入四舍六入、恰好一半时取偶数。后者进一步把局部对比度与结构的乘积下限设为 0，再参与平均。 |

输出可以帮你定位分数对哪些设置敏感。库版本、浮点精度、填充、下采样、数据集和图像解码仍可能影响结果，单凭总分无法反推论文用了哪套参数。

[测试与交叉验证方法](README.md#reproduce-the-checks) · [MIT 许可证](LICENSE)
