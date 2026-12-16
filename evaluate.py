"""Score saved RGB fusion outputs on MSRS using the paper's metric definitions."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from waverelfusion.images import images_by_stem, luminance, paired_images, read_image, read_pair
from waverelfusion.metrics import NAMES, evaluate_one, summarize


def score(sample):
    _, visible_path, infrared_path, fused_path, label_path = sample
    visible, infrared = read_pair(visible_path, infrared_path)
    fused = luminance(read_image(fused_path, flag=cv2.IMREAD_COLOR))
    labels = read_image(label_path)
    if fused.shape != infrared.shape or labels.shape != infrared.shape or min(fused.shape) < 2:
        raise ValueError(f"Invalid fusion output or annotation dimensions for {infrared_path.stem}")
    return evaluate_one((fused, luminance(visible), infrared, labels == 2))


def init_worker():
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fused-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/msrs_scores.csv"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    try:
        root = args.data_root / "test"
        pairs = paired_images(root / "vi", root / "ir")
        fused = images_by_stem(args.fused_dir)
        labels = images_by_stem(root / "Segmentation_labels")
        expected = {name for name, _, _ in pairs}
        for name, images in (("Fused images", fused), ("Annotations", labels)):
            if images.keys() != expected:
                raise ValueError(
                    f"{name} must match the test split. Missing: {sorted(expected - images.keys())[:5]}. "
                    f"Extra: {sorted(images.keys() - expected)[:5]}."
                )
        samples = [(name, vi, ir, fused[name], labels[name]) for name, vi, ir in pairs]
        if args.workers == 1:
            init_worker()
            rows = list(map(score, samples))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
                rows = list(pool.map(score, samples, chunksize=8))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Image", *NAMES))
            for sample, row in zip(samples, rows):
                writer.writerow((sample[0], *(value if np.isfinite(value) else "" for value in row)))
        groups = {"All": rows}
        for name, suffix in (("Day", "D"), ("Night", "N")):
            selected = [row for sample, row in zip(samples, rows) if sample[0].endswith(suffix)]
            if selected:
                groups[name] = selected
        for name, group_rows in groups.items():
            summary = summarize(group_rows)
            values = "  ".join(f"{k}={v:.4f}" for k, v in summary.items() if v is not None)
            eligible = np.isfinite(np.asarray(group_rows)[:, NAMES.index("PCR")]).sum()
            print(f"{name} ({len(group_rows)} pairs, {eligible} PCR): {values}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved per-image scores to {args.output}")


if __name__ == "__main__":
    main()
