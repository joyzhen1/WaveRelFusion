"""Relation-preserving training objective and signed wavelet detail supervision."""

import torch
import torch.nn.functional as F

WINDOW = 31
KEEP_RATIO = 0.7
W_DETAIL = 80.0
W_RELATION = 4.0


def local_mean(x, k):
    """Average the neighborhood over in-image samples."""
    p = k // 2
    x = F.avg_pool2d(x, (k, 1), 1, (p, 0), count_include_pad=False)
    return F.avg_pool2d(x, (1, k), 1, (0, p), count_include_pad=False)


def relation(x, k=WINDOW):
    return x - local_mean(x, k)


def hot_weight(ir, k=WINDOW, center=0.2, width=0.05):
    c = F.relu(relation(ir, k))
    c = c / (c.amax((2, 3), keepdim=True) + 1e-6)
    return torch.sigmoid((c - center) / width)


def stationary_haar(x, levels=3):
    low, details = x, []
    for k in range(levels):
        s = 2 ** k
        p = F.pad(low, (0, s, 0, s), mode="replicate")
        a, b, c, d = p[..., :-s, :-s], p[..., s:, :-s], p[..., :-s, s:], p[..., s:, s:]
        details.append(torch.cat(((a + b - c - d) / 4, (a - b + c - d) / 4, (a - b - c + d) / 4), 1))
        low = (a + b + c + d) / 4
    return details


def intensity_term(f, y, ir):
    return F.l1_loss(f, torch.maximum(y, ir))


def detail_term(f, y, ir, hot):
    total = 0
    for df, dy, di in zip(stationary_haar(f), stationary_haar(y), stationary_haar(ir)):
        stronger = torch.where(dy.abs() >= di.abs(), dy, di)
        total = total + F.l1_loss(df, hot * di + (1 - hot) * stronger)
    return total


def relation_term(f, ir, hot):
    gap = F.relu(KEEP_RATIO * relation(ir) - relation(f))
    return (hot * gap).sum() / (hot.sum() + 1e-6)


def fusion_loss(fused, visible, infrared):
    hot = hot_weight(infrared)
    intensity = intensity_term(fused, visible, infrared)
    detail = W_DETAIL * detail_term(fused, visible, infrared, hot)
    contrast = W_RELATION * relation_term(fused, infrared, hot)
    return intensity + detail + contrast
