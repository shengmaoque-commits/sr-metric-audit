"""Fail closed on ambiguous filenames, silent precision loss and mismatched pairs."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED = {".png", ".jpg", ".jpeg"}


def _index(root, suffix):
    if not root.is_dir():
        raise ValueError(f"Missing input directory: {root}")
    files = {}
    known_images = Image.registered_extensions()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED:
            if ext in known_images:
                raise ValueError(f"Unsupported image: {path}. Use 8-bit PNG or JPEG")
            continue
        if suffix and (not path.stem.endswith(suffix) or path.stem == suffix):
            raise ValueError(f"Expected a name followed by {suffix!r} in {path}")
        relative = path.relative_to(root)
        stem = relative.stem.removesuffix(suffix)
        if stem in (".", ".."):
            raise ValueError(f"Invalid pairing key for {path}")
        key = (relative.parent / stem).as_posix()
        if key in files:
            raise ValueError(f"Duplicate key {key!r}: {files[key]} and {path}")
        files[key] = path
    return files


def _decode(path):
    raw = path.read_bytes()
    # Pillow can silently expose a 16-bit RGB PNG as mode RGB. Check IHDR first.
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[24:25] != b"\x08":
        raise ValueError(f"Expected 8-bit PNG: {path}")
    with Image.open(BytesIO(raw)) as image:
        if (
            image.format not in ("PNG", "JPEG")
            or image.mode not in ("RGB", "L")
            or "transparency" in image.info
            or getattr(image, "is_animated", False)
        ):
            raise ValueError(f"Expected a single opaque RGB or grayscale PNG/JPEG: {path}")
        pixels = np.array(image.convert("RGB"))
    return pixels, hashlib.sha256(raw).hexdigest()


def paired_images(sr_root: Path, gt_root: Path, sr_suffix="", gt_suffix=""):
    sr = _index(sr_root, sr_suffix)
    gt = _index(gt_root, gt_suffix)
    if sr.keys() != gt.keys():
        missing_sr = sorted(gt.keys() - sr.keys())
        missing_gt = sorted(sr.keys() - gt.keys())
        raise ValueError(
            f"Unpaired files. Missing SR ({len(missing_sr)}): {missing_sr[:5]}. "
            f"Missing GT ({len(missing_gt)}): {missing_gt[:5]}"
        )
    if not sr:
        raise ValueError("No PNG or JPEG pairs found")
    for key in sorted(sr):
        x, sr_hash = _decode(sr[key])
        y, gt_hash = _decode(gt[key])
        # Prefix relative paths so spreadsheet readers treat them as text.
        info = {
            "key": "./" + key,
            "sr_file": "./" + sr[key].relative_to(sr_root).as_posix(),
            "gt_file": "./" + gt[key].relative_to(gt_root).as_posix(),
            "sr_sha256": sr_hash,
            "gt_sha256": gt_hash,
        }
        yield info, x, y
