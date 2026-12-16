"""WaveRelFusion network for aligned visible luminance and infrared inputs."""

import torch
import torch.nn as nn
import torch.nn.functional as F



# Gradient residual dense blocks adapted from the SeAFusion backbone.
class ConvLeakyRelu2d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), 0.2)


class ConvBnLeakyRelu2d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)  # Kept for compatibility with pretrained checkpoints.

    def forward(self, x):
        return F.leaky_relu(self.conv(x), 0.2)


class ConvBnTanh2d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)  # Kept for compatibility with pretrained checkpoints.

    def forward(self, x):
        return torch.tanh(self.conv(x)) / 2 + 0.5


class Sobelxy(nn.Module):

    def __init__(self, c):
        super().__init__()
        k = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]])
        self.convx = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.convy = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        with torch.no_grad():
            self.convx.weight.copy_(k)
            self.convy.weight.copy_(k.T)

    def forward(self, x):
        return self.convx(x).abs() + self.convy(x).abs()


class Conv1(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        return self.conv(x)


class DenseBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = ConvLeakyRelu2d(c, c)
        self.conv2 = ConvLeakyRelu2d(2 * c, c)

    def forward(self, x):
        x = torch.cat((x, self.conv1(x)), 1)
        return torch.cat((x, self.conv2(x)), 1)


class RGBD(nn.Module):

    def __init__(self, c_in, c_out):
        super().__init__()
        self.dense = DenseBlock(c_in)
        self.convdown = Conv1(3 * c_in, c_out)
        self.sobelconv = Sobelxy(c_in)
        self.convup = Conv1(c_in, c_out)

    def forward(self, x):
        return F.leaky_relu(self.convdown(self.dense(x)) + self.convup(self.sobelconv(x)), 0.1)



def haar_dwt(x):
    """Decompose features into low frequency and three detail subbands."""
    a, b, c, d = x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]
    low = (a + b + c + d) / 2
    high = torch.cat(((a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2), 1)
    return low, high


def haar_idwt(low, high):
    p, q, r = high.chunk(3, 1)
    n, c, h, w = low.shape
    out = low.new_zeros(n, c, 2 * h, 2 * w)
    out[..., ::2, ::2] = (low + p + q + r) / 2
    out[..., 1::2, ::2] = (low + p - q - r) / 2
    out[..., ::2, 1::2] = (low - p + q - r) / 2
    out[..., 1::2, 1::2] = (low - p - q + r) / 2
    return out


class CrossAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, context):
        n, length, dim = x.shape

        def split(t):
            return t.view(n, -1, self.h, dim // self.h).transpose(1, 2)

        k, v = self.kv(context).chunk(2, -1)
        y = F.scaled_dot_product_attention(split(self.q(x)), split(k), split(v))
        return x + self.o(y.transpose(1, 2).reshape(n, length, dim))


class WaveContextFusion(nn.Module):
    def __init__(self, c=48, h=16, levels=3):
        super().__init__()
        self.lv = levels
        d = 2 * h
        self.rv = nn.Conv2d(c, h, 1)
        self.ri = nn.Conv2d(c, h, 1)
        self.gh = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * h, h, 3, 1, 1), nn.LeakyReLU(0.2), nn.Conv2d(h, h, 1))
            for _ in range(levels))
        self.ev = nn.Conv2d(h, d, 2, 2)
        self.ei = nn.Conv2d(h, d, 2, 2)
        self.a = nn.ModuleList((CrossAttention(d), CrossAttention(d)))
        self.gl = nn.Sequential(nn.Conv2d(2 * d, d, 3, 1, 1), nn.LeakyReLU(0.2), nn.Conv2d(d, h, 1))
        self.up = nn.Conv2d(2 * d, h, 1)
        self.out = nn.Conv2d(h + 2 * c, 2 * c, 1)

    @staticmethod
    def energy(high):
        return sum(t.abs() for t in high.chunk(3, 1))

    def forward(self, feat_vi, feat_ir):
        v, i = self.rv(feat_vi), self.ri(feat_ir)

        details = []
        for gate in self.gh:
            v, high_v = haar_dwt(v)
            i, high_i = haar_dwt(i)
            g = torch.sigmoid(gate(torch.cat((self.energy(high_v), self.energy(high_i)), 1))).repeat(1, 3, 1, 1)
            details.append(g * high_i + (1 - g) * high_v)

        tv, ti = self.ev(v), self.ei(i)
        n, d, hh, ww = tv.shape
        sv, si = tv.flatten(2).transpose(1, 2), ti.flatten(2).transpose(1, 2)
        z = torch.cat([t.transpose(1, 2).reshape(n, d, hh, ww) for t in (self.a[0](sv, si), self.a[1](si, sv))], 1)

        def resize(t):
            return F.interpolate(t, size=v.shape[-2:], mode="bilinear")

        g = torch.sigmoid(resize(self.gl(z)))
        low = g * i + (1 - g) * v + resize(self.up(z))

        for high in reversed(details):
            low = haar_idwt(low, high)
        return F.leaky_relu(self.out(torch.cat((low, feat_vi, feat_ir), 1)), 0.2)


class FusionNet(nn.Module):
    """Map two [N, 1, H, W] tensors in [0, 1] to fused luminance."""

    def __init__(self):
        super().__init__()
        self.vis_conv = ConvLeakyRelu2d(1, 16)
        self.vis_rgbd1 = RGBD(16, 32)
        self.vis_rgbd2 = RGBD(32, 48)
        self.inf_conv = ConvLeakyRelu2d(1, 16)
        self.inf_rgbd1 = RGBD(16, 32)
        self.inf_rgbd2 = RGBD(32, 48)
        self.decode4 = ConvBnLeakyRelu2d(96, 64)
        self.decode3 = ConvBnLeakyRelu2d(64, 32)
        self.decode2 = ConvBnLeakyRelu2d(32, 16)
        self.decode1 = ConvBnTanh2d(16, 1)
        self.mix = WaveContextFusion()

    def forward(self, y, ir):
        v = self.vis_rgbd2(self.vis_rgbd1(self.vis_conv(y)))
        i = self.inf_rgbd2(self.inf_rgbd1(self.inf_conv(ir)))
        x = self.mix(v, i)
        return self.decode1(self.decode2(self.decode3(self.decode4(x))))
