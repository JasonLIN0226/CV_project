"""Diagnostic for TF32 convolution arithmetic on paired frames of the original cache."""
import torch
from torch.nn import functional as F


def tf32(x):
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError("Finite single-precision convolution operands required")
    bits = x.contiguous().view(torch.int32)
    return ((bits + 4095 + ((bits >> 13) & 1)) & ~8191).view(torch.float32)


def match_projection(encoder):
    convs = [m for m in encoder.model.modules() if isinstance(m, torch.nn.Conv2d)]
    if len(convs) != 1 or convs[0].kernel_size != (14, 14):
        raise ValueError("Unexpected patch projection")
    layer = convs[0]
    normal = layer.forward
    weight = tf32(layer.weight)

    def project(x):
        if len(x) == 1:
            return normal(x)
        if len(x) != 2:
            raise ValueError("Require original two-frame batches")
        return F.conv2d(tf32(x), weight, layer.bias, layer.stride, layer.padding,
                        layer.dilation, layer.groups)

    layer.forward = project
