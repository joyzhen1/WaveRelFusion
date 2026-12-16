"""Image fusion metrics and aggregation used for the MSRS evaluation."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import convolve, gaussian_filter

NAMES = ("VIF", "Qabf", "MI", "SF", "SCD", "PCR", "WLC")


def spatial_frequency(x):
    return math.sqrt(np.mean((x[:, 1:] - x[:, :-1]) ** 2) + np.mean((x[1:] - x[:-1]) ** 2))


def mutual_information(a, b):
    a, b = a.astype(np.int64).ravel(), b.astype(np.int64).ravel()
    joint = np.bincount(a * 256 + b, minlength=65536).reshape(256, 256) / a.size
    outer = joint.sum(1, keepdims=True) @ joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / outer[nz])).sum())


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def scd(f, ir, vi):
    return _corr(f - vi, ir) + _corr(f - ir, vi)


def vif(ref, dist, noise=2.0):
    num = den = 0.0
    for scale in range(1, 5):
        sd = (2 ** (5 - scale) + 1) / 5.0
        if scale > 1:
            ref, dist = gaussian_filter(ref, sd)[::2, ::2], gaussian_filter(dist, sd)[::2, ::2]
        m1, m2 = gaussian_filter(ref, sd), gaussian_filter(dist, sd)
        s1 = np.maximum(gaussian_filter(ref * ref, sd) - m1 ** 2, 0)
        s2 = np.maximum(gaussian_filter(dist * dist, sd) - m2 ** 2, 0)
        s12 = gaussian_filter(ref * dist, sd) - m1 * m2
        g = s12 / (s1 + 1e-10)
        sv = s2 - g * s12
        flat = s1 < 1e-10
        g[flat], sv[flat], s1[flat] = 0, s2[flat], 0
        flat = s2 < 1e-10
        g[flat], sv[flat] = 0, 0
        neg = g < 0
        sv[neg], g[neg] = s2[neg], 0
        sv = np.maximum(sv, 1e-10)
        num += np.log10(1 + g ** 2 * s1 / (sv + noise)).sum()
        den += np.log10(1 + s1 / noise).sum()
    return float(num / den) if den > 0 else 0.0


_SX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)


def _edge(x):
    gx, gy = convolve(x, _SX, mode="nearest"), convolve(x, _SX.T, mode="nearest")
    return np.sqrt(gx ** 2 + gy ** 2), np.arctan(gy / (gx + 1e-12))


def qabf(f, ir, vi):
    gf, af = _edge(f)

    def keep(src):
        gs, as_ = _edge(src)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(gs > gf, gf / gs, np.where(gs == gf, 1.0, gs / gf))
        a = 1 - np.abs(as_ - af) / (np.pi / 2)
        return 0.9994 / (1 + np.exp(-15 * (np.nan_to_num(g) - 0.5))) * 0.9879 / (1 + np.exp(-22 * (a - 0.8))), gs

    qi, wi = keep(ir)
    qv, wv = keep(vi)
    den = (wi + wv).sum()
    return float((qi * wi + qv * wv).sum() / den) if den > 0 else 0.0


def person_contrast(f, ir, mask, k=31):
    from .loss import relation
    if mask is None:
        return float("nan")
    ci, cf = (relation(torch.from_numpy(x / 255).float()[None, None], k)[0, 0] for x in (ir, f))
    m = torch.from_numpy(mask) & (ci > 0.02)
    return float(cf[m].mean() / ci[m].mean()) if m.sum() > 50 else float("nan")


def wlc(f, ir, eps=1e-3):
    f, ir = (torch.from_numpy(x / 255).float()[None, None] for x in (f, ir))
    obj = (ir >= torch.quantile(ir.flatten(), 0.98)).float()
    ring = F.max_pool2d(obj, 5, 1, 2) - obj
    if not ring.any():
        return float("nan")
    mo, mb = (f * obj).sum() / obj.sum(), (f * ring).sum() / ring.sum()
    return float((mo - mb) / (mb + eps))


def evaluate_one(args):
    fused, vi, ir, mask = args
    f, v, i = (x.astype(np.float64) for x in (fused, vi, ir))
    return [vif(i, f) + vif(v, f), qabf(f, i, v), mutual_information(f, i) + mutual_information(f, v),
            spatial_frequency(f), scd(f, i, v), person_contrast(f, i, mask), wlc(f, i)]

def summarize(rows):
    result = {}
    for name, values in zip(NAMES, np.asarray(rows).T):
        values = values[np.isfinite(values)]
        if not len(values):
            result[name] = None
        else:
            reduce = np.median if name == "WLC" else np.mean
            result[name] = float(reduce(values))
    return result
