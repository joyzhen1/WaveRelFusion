"""Checkpoint loading and inference on paired luminance images."""

import numpy as np
import torch
from torch.nn import functional as F

from .model import FusionNet


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable with the current PyTorch installation.")
    return torch.device(requested)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FusionNet()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.inference_mode()
def fuse(model, visible, infrared, device):
    """Fuse aligned uint8 arrays, padding each spatial dimension to a multiple of 16."""
    h, w = visible.shape
    x = torch.from_numpy(np.stack((visible, infrared))).to(device).float()[:, None] / 255
    if h % 16 or w % 16:
        x = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate")
    output = model(x[:1], x[1:])[0, 0, :h, :w].clamp(0, 1)
    return np.rint(output.float().cpu().numpy() * 255).astype(np.uint8)
