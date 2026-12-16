"""Train WaveRelFusion on the MSRS training split."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from waverelfusion.images import luminance, paired_images, read_pair
from waverelfusion.loss import KEEP_RATIO, W_DETAIL, W_RELATION, WINDOW, fusion_loss
from waverelfusion.model import FusionNet
from waverelfusion.runtime import resolve_device


ROOT = Path(__file__).resolve().parent


class RandomCrops:
    def __init__(self, pairs, crop_size, seed):
        x = []
        for _, vi_path, ir_path in pairs:
            visible, infrared = read_pair(vi_path, ir_path)
            x.append(np.stack((luminance(visible), infrared)))
        self.images = torch.from_numpy(np.stack(x))
        self.crop_size = crop_size
        self.rng = np.random.default_rng(1000 + seed)
        if min(self.images.shape[-2:]) < crop_size:
            raise ValueError("Crop size exceeds the input image dimensions.")

    def batch(self, batch_size, device):
        crop = self.crop_size
        h, w = self.images.shape[-2:]
        idx = self.rng.integers(0, len(self.images), batch_size)
        top = self.rng.integers(0, h - crop + 1, batch_size)
        left = self.rng.integers(0, w - crop + 1, batch_size)
        flip = self.rng.random(batch_size) < 0.5
        patches = []
        for i, t, l, f in zip(idx, top, left, flip):
            patch = self.images[i, :, t:t + crop, l:l + crop]
            patches.append(patch.flip(-1) if f else patch)
        batch = torch.stack(patches).to(device=device, dtype=torch.float32) / 255
        return batch[:, :1], batch[:, 1:]


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.output.is_file():
        raise ValueError(f"Output directory is a file: {args.output}")
    output = args.output
    final = output / "final.pth"
    progress = output / "last.pth"
    if final.exists() or (progress.exists() and not args.resume):
        raise ValueError("Choose a fresh output directory or use --resume with a partial run.")
    if args.resume and not progress.is_file():
        raise ValueError(f"Resume checkpoint not found: {progress}")

    split = args.data_root / "train"
    all_pairs = paired_images(split / "vi", split / "ir")
    held_out = set(args.validation_list.read_text(encoding="utf-8-sig").split())
    missing = held_out - {name for name, _, _ in all_pairs}
    if missing:
        raise ValueError(f"Validation IDs missing from the training split: {sorted(missing)[:5]}")
    pairs = [pair for pair in all_pairs if pair[0] not in held_out]
    if not pairs:
        raise ValueError("The validation list leaves no pairs for training.")

    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    settings = {
        "net": "wave", "loss": "wavelet_relation",
        "STEPS": args.steps, "BATCH_SIZE": args.batch_size, "CROP": args.crop_size,
        "LR": 1e-3, "LR_MIN": 1e-5, "W_DETAIL": W_DETAIL, "W_RELATION": W_RELATION,
        "KEEP_RATIO": KEEP_RATIO, "WINDOW": WINDOW, "seed": args.seed, "bf16": amp,
        "training_ids": [name for name, _, _ in pairs],
    }
    print(f"Training on {len(pairs)} pairs with {len(held_out)} held out, using {device}.", flush=True)
    crops = RandomCrops(pairs, args.crop_size, args.seed)
    model = FusionNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["LR"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=settings["LR_MIN"]
    )
    start = 0
    skipped = 0
    if args.resume:
        saved = torch.load(progress, map_location=device, weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Training settings and split must match the resume checkpoint.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        crops.rng.bit_generator.state = saved["rng"]
        start = saved["step"]
        skipped = saved["skipped"]

    output.mkdir(parents=True, exist_ok=True)
    for step in range(start + 1, args.steps + 1):
        vi, ir = crops.batch(args.batch_size, device)
        optimizer.zero_grad()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            fused = model(vi, ir)
        loss = fusion_loss(fused.float(), vi, ir)
        if torch.isfinite(loss):
            loss.backward()
            optimizer.step()
        else:
            skipped += 1
            if skipped > 20:
                raise RuntimeError("Too many non-finite losses.")
        scheduler.step()
        if step % 100 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}  loss={loss.item():.5f}", flush=True)
        if step % 1000 == 0 and step < args.steps:
            save_checkpoint(progress, {
                "model": model.state_dict(), "settings": settings, "step": step,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": crops.rng.bit_generator.state, "skipped": skipped,
            })
    save_checkpoint(final, {"model": model.state_dict(), "settings": settings})
    progress.unlink(missing_ok=True)
    print(f"Saved {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--validation-list", type=Path, default=ROOT / "splits/msrs_val.txt")
    parser.add_argument("--output", type=Path, default=Path("runs/msrs_seed0"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fp32", action="store_true", help="Disable CUDA bfloat16 autocasting.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.crop_size < 16 or args.crop_size % 16:
        parser.error("Steps and batch size must be positive. Crop size must be a positive multiple of 16.")
    try:
        train(args, resolve_device(args.device))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
