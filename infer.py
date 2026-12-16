"""Generate fused PNG images from aligned visible and infrared inputs."""

import argparse
from pathlib import Path

from waverelfusion.images import colorize, luminance, paired_images, read_pair, write_png
from waverelfusion.runtime import fuse, load_model, resolve_device


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visible", type=Path, required=True, help="Visible image or directory.")
    parser.add_argument("--infrared", type=Path, required=True, help="Infrared image or directory.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/msrs_seed0.pth")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--grayscale", action="store_true", help="Save fused luminance only.")
    args = parser.parse_args()

    try:
        pairs = paired_images(args.visible, args.infrared)
        targets = [args.output / f"{name}.png" for name, _, _ in pairs]
        sources = {path.resolve() for _, vi, ir in pairs for path in (vi, ir)}
        if any(path.resolve() in sources for path in targets):
            raise ValueError("Choose an output directory that does not overwrite the input images.")
        device = resolve_device(args.device)
        model = load_model(args.checkpoint, device)
        for (_, vi_path, ir_path), target in zip(pairs, targets):
            vi, ir = read_pair(vi_path, ir_path)
            fused = fuse(model, luminance(vi), ir, device)
            write_png(target, fused if args.grayscale else colorize(fused, vi))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Saved {len(pairs)} fused PNG image(s) to {args.output} using {device}.")


if __name__ == "__main__":
    main()
