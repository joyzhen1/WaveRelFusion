"""Image I/O and the luminance/chrominance conversion used in the paper."""

from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(path, flag=cv2.IMREAD_GRAYSCALE):
    image = cv2.imdecode(np.fromfile(path, np.uint8), flag)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def write_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    encoded.tofile(path)


def luminance(bgr):
    b, g, r = bgr.astype(np.float32).transpose(2, 0, 1)
    return np.rint(0.114 * b + 0.587 * g + 0.299 * r).astype(np.uint8)


def colorize(fused, bgr):
    """Reconstruct a color image using fused luminance and visible chrominance."""
    b, g, r = (bgr[..., k].astype(np.float32) / 255 for k in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = np.clip((r - y) * 0.713 + 0.5, 0, 1) - 0.5
    cb = np.clip((b - y) * 0.564 + 0.5, 0, 1) - 0.5
    f = fused.astype(np.float32) / 255
    out = np.stack((f + 1.773 * cb, f - 0.714 * cr - 0.344 * cb, f + 1.403 * cr), -1)
    return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)


def read_pair(visible_path, infrared_path):
    visible = read_image(visible_path, cv2.IMREAD_COLOR)
    infrared = read_image(infrared_path)
    if visible.shape[:2] != infrared.shape:
        raise ValueError(f"Image dimensions differ for {visible_path} and {infrared_path}")
    return visible, infrared


def images_by_stem(folder: Path):
    entries = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in entries:
                raise ValueError(f"Multiple images have the stem {path.stem!r} in {folder}")
            entries[path.stem] = path
    if not entries:
        raise ValueError(f"No supported images found in {folder}")
    return entries


def paired_images(visible: Path, infrared: Path):
    if visible.is_file() and infrared.is_file():
        return [(infrared.stem, visible, infrared)]
    if visible.is_dir() and infrared.is_dir():
        vis, ir = images_by_stem(visible), images_by_stem(infrared)
        if vis.keys() != ir.keys():
            raise ValueError(
                f"Unmatched image names. Visible only: {sorted(vis.keys() - ir.keys())[:5]}. "
                f"Infrared only: {sorted(ir.keys() - vis.keys())[:5]}."
            )
        return [(name, vis[name], ir[name]) for name in ir]
    raise ValueError("Pass two existing image files or two image directories.")
