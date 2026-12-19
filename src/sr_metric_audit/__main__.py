"""Command-line entry point."""

import argparse
from pathlib import Path

from .demo import demo_pairs
from .pairs import paired_images
from .report import run


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare PSNR/SSIM protocols on the same image pairs."
    )
    parser.add_argument("--sr", type=Path, help="Super-resolved image directory")
    parser.add_argument("--gt", type=Path, help="Ground-truth image directory")
    parser.add_argument("--sr-suffix", default="", help="Required suffix to strip, e.g. _x4")
    parser.add_argument("--gt-suffix", default="", help="Required suffix to strip from GT stems")
    parser.add_argument("--crop", type=int, nargs="+", help="Pixels per side, e.g. 0 4 (default 0)")
    parser.add_argument("--out", required=True, type=Path, help="New report directory")
    parser.add_argument(
        "--demo", action="store_true", help="Use two synthetic pairs (default crop 0 4)"
    )
    args = parser.parse_args(argv)
    crops = args.crop or ([0, 4] if args.demo else [0])
    if min(crops) < 0 or len(crops) != len(set(crops)):
        parser.error("Use unique non-negative crop values")
    if args.demo:
        if args.sr or args.gt or args.sr_suffix or args.gt_suffix:
            parser.error("Use --demo without input folders or suffixes")
        pairs = demo_pairs()
    else:
        if not args.sr or not args.gt:
            parser.error("Provide --sr and --gt together, or use --demo")
        pairs = paired_images(args.sr, args.gt, args.sr_suffix, args.gt_suffix)
    try:
        report = run(
            pairs,
            args.out,
            crops,
            demo=args.demo,
            sr_suffix=args.sr_suffix,
            gt_suffix=args.gt_suffix,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report)
    print(f"Saved to {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
