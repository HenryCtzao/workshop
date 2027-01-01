"""Small fully convolutional inspection model. Input is N x 1 x H x W in [0,255]."""
import torch
from torch import nn
import torch.nn.functional as F


def features(x, contrast):
    x = x.float()
    centered = x - x.mean((2, 3), keepdim=True)
    std = centered.square().mean((2, 3), keepdim=True).clamp_min(25.).sqrt()
    z = (centered/std).clamp(-6., 6.)
    if contrast:
        residual = z - F.avg_pool2d(z, 9, 1, 4, count_include_pad=False)
    else:
        residual = torch.zeros_like(z)
    return torch.cat((z, residual), 1)


def score_map(logits):
    return logits.float().flatten(1).topk(24, dim=1).values.mean(1)


def block(ch_in, ch_out):
    return nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(ch_out), nn.SiLU(),
                         nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(ch_out), nn.SiLU())


def merge(x, skip):
    return torch.cat((F.interpolate(x, scale_factor=2, mode='nearest'), skip), dim=1)


class Inspector(nn.Module):
    def __init__(self, contrast):
        super().__init__()
        self.contrast = contrast
        self.first = block(2, 8)
        self.down1 = block(8, 16)
        self.down2 = block(16, 32)
        self.context = block(32, 48)
        self.up2 = block(48+32, 32)
        self.up1 = block(32+16, 16)
        self.up0 = block(16+8, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        a = self.first(features(x, self.contrast))
        b = self.down1(F.max_pool2d(a, 2))
        c = self.down2(F.max_pool2d(b, 2))
        z = self.context(F.max_pool2d(c, 2))
        z = self.up2(merge(z, c))
        z = self.up1(merge(z, b))
        return self.out(self.up0(merge(z, a))).float()


def loss_fn(logits, mask):
    target = mask.float()
    pos = target.flatten(1).amax(1)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    bce = (loss * (1 + 19*target)).mean()
    p = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2*(p*target).sum(axes)+1)/((p+target).sum(axes)+1)
    seg = ((1-dice)*pos).sum()/pos.sum().clamp_min(1)
    classification = F.binary_cross_entropy_with_logits(score_map(logits), pos)
    return bce + .25*seg + .10*classification
