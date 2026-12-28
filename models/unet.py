"""The approved four-stage BraTS2020 U-Net 2D."""

import torch
from torch import nn


def double_conv(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
    )


class UNet2D(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        bottleneck = 2 * channels[-1]
        decoder_channels = channels[::-1]
        self.encoder = nn.ModuleList(double_conv(a, b) for a, b in zip((4, *channels), channels))
        self.pool = nn.MaxPool2d(2, stride=2)
        self.bottleneck = double_conv(channels[-1], bottleneck)
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2)
                                for a, b in zip((bottleneck, *decoder_channels), decoder_channels))
        self.decoder = nn.ModuleList(double_conv(2 * n, n) for n in decoder_channels)
        self.projection = nn.Conv2d(channels[0], 4, 1)

    def forward(self, image):
        skips = []
        for encode in self.encoder:
            image = encode(image)
            skips.append(image)
            image = self.pool(image)
        image = self.bottleneck(image)
        for up, decode, skip in zip(self.up, self.decoder, reversed(skips)):
            image = decode(torch.cat((up(image), skip), dim=1))
        return self.projection(image)
