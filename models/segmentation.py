"""Architectures for the fixed seven-model comparison."""

import torch
from torch import nn

from models.unet import UNet2D


# Per-model geometry and batch budget. 3D shapes use Z, X, Y.
MODELS = {
    "unet2d": dict(dim=2, multiple=16, batch_size=8, channels=(32, 64, 128, 256)),
    "unetpp2d": dict(dim=2, multiple=16, batch_size=8, channels=(24, 48, 96, 192, 384)),
    "deeplabv3plus2d": dict(dim=2, multiple=16, batch_size=8, encoder="resnet34", decoder_channels=128,
                           atrous_rates=(12, 24, 36)),
    "swinunet2d": dict(dim=2, multiple=32, batch_size=4, width=48, window=7),
    "unet3d": dict(dim=3, multiple=16, batch_size=2, channels=(16, 32, 64, 128, 256), patch=(64, 64, 64)),
    "unetpp3d": dict(dim=3, multiple=16, batch_size=2, channels=(16, 32, 64, 128, 256), patch=(64, 64, 64)),
    "swinunetr3d": dict(dim=3, multiple=32, batch_size=1, width=24, patch=(64, 64, 64)),
}


def padded_shape(shape, multiple, minimum):
    return tuple(((max(size, base) + multiple - 1) // multiple) * multiple
                 for size, base in zip(shape, minimum, strict=True))


class ConvUNet(nn.Module):
    """Volumetric U-Net or U-Net++ with dense intermediate nodes."""

    def __init__(self, dim, channels, *, nested):
        super().__init__()
        conv, norm, pool, up = (
            (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.ConvTranspose2d)
            if dim == 2 else (nn.Conv3d, nn.BatchNorm3d, nn.MaxPool3d, nn.ConvTranspose3d)
        )

        def block(a, b):
            return nn.Sequential(conv(a, b, 3, padding=1), norm(b), nn.ReLU(inplace=True),
                                 conv(b, b, 3, padding=1), norm(b), nn.ReLU(inplace=True))

        self.pool = pool(2)
        self.encoder = nn.ModuleList(block(a, b) for a, b in zip((4, *channels), channels))
        self.nodes = ([(row, col) for col in range(1, len(channels)) for row in range(len(channels) - col)]
                      if nested else [(row, 1) for row in reversed(range(len(channels) - 1))])
        self.nested = nested
        self.up = nn.ModuleDict({f"{r}_{c}": up(channels[r + 1], channels[r], 2, stride=2) for r, c in self.nodes})
        self.decode = nn.ModuleDict({f"{r}_{c}": block((c + 1) * channels[r], channels[r])
                                     for r, c in self.nodes})
        self.project = conv(channels[0], 4, 1)

    def forward(self, x):
        nodes = {}
        for row, encode in enumerate(self.encoder):
            x = encode(x if row == 0 else self.pool(x))
            nodes[row, 0] = x
        for row, col in self.nodes:
            key = f"{row}_{col}"
            below = (row + 1, col - 1) if self.nested else (row + 1, int((row + 1, 1) in nodes))
            skip = [nodes[row, j] for j in range(col)]
            nodes[row, col] = self.decode[key](torch.cat((*skip, self.up[key](nodes[below])), dim=1))
        return self.project(nodes[self.nodes[-1]])


class SwinUNet2D(nn.Module):
    """Windowed and shifted-window Swin blocks on both sides of a U-shaped network."""

    def __init__(self, width, window):
        super().__init__()
        from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock

        dims = [width * 2**i for i in range(4)]

        def stage(level):
            return nn.Sequential(*(
                SwinTransformerBlock(dims[level], 3 * 2**level, [window, window], [shift, shift])
                for shift in (0, window // 2)
            ))

        self.embed = nn.Conv2d(4, width, 4, stride=4)
        self.encoder = nn.ModuleList(stage(i) for i in range(4))
        self.merge = nn.ModuleList(PatchMerging(n) for n in dims[:-1])
        self.expand = nn.ModuleList(nn.ConvTranspose2d(dims[i + 1], dims[i], 2, stride=2)
                                    for i in reversed(range(3)))
        self.fuse = nn.ModuleList(nn.Linear(2 * dims[i], dims[i]) for i in reversed(range(3)))
        self.decoder = nn.ModuleList(stage(i) for i in reversed(range(3)))
        self.project = nn.ConvTranspose2d(width, 4, 4, stride=4)

    def forward(self, x):
        x = self.embed(x).movedim(1, -1)
        skips = []
        for merge, encode in zip(self.merge, self.encoder):
            x = encode(x)
            skips.append(x)
            x = merge(x)
        x = self.encoder[-1](x)
        for up, fuse, decode, skip in zip(self.expand, self.fuse, self.decoder, reversed(skips)):
            x = up(x.movedim(-1, 1)).movedim(1, -1)
            x = decode(fuse(torch.cat((x, skip), dim=-1)))
        return self.project(x.movedim(-1, 1))


def build_model(model_id, spec):
    if model_id == "unet2d":
        return UNet2D(channels=spec["channels"])
    if model_id in ("unetpp2d", "unet3d", "unetpp3d"):
        return ConvUNet(spec["dim"], spec["channels"], nested=model_id != "unet3d")
    if model_id == "deeplabv3plus2d":
        from segmentation_models_pytorch import DeepLabV3Plus

        return DeepLabV3Plus(encoder_name=spec["encoder"], encoder_weights=None, encoder_output_stride=16,
                             decoder_channels=spec["decoder_channels"], decoder_atrous_rates=spec["atrous_rates"],
                             in_channels=4, classes=4)
    if model_id == "swinunet2d":
        return SwinUNet2D(spec["width"], spec["window"])
    if model_id == "swinunetr3d":
        from monai.networks.nets import SwinUNETR

        return SwinUNETR(in_channels=4, out_channels=4, feature_size=spec["width"], spatial_dims=3,
                         use_checkpoint=True)
    raise ValueError(f"Unknown segmentation model: {model_id}")
