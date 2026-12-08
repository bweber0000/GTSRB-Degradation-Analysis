"""Compact CNN from the proposal.

Three blocks with 32, 64, 128 filters, each:
conv 3x3 -> batch norm -> ReLU -> conv 3x3 -> batch norm -> ReLU -> 2x2 max-pool -> dropout(0.25),
then global average pooling -> dropout(0.5) -> fully connected layer with 43 outputs.
`dropout=False` / `batchnorm=False` remove those layers for the RQ3 ablations.
"""
import torch.nn as nn

from .data import NUM_CLASSES


def conv_block(in_channels, out_channels, dropout, batchnorm):
    layers = []
    for c_in in (in_channels, out_channels):
        layers.append(nn.Conv2d(c_in, out_channels, 3, padding=1, bias=not batchnorm))
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(2))
    if dropout:
        layers.append(nn.Dropout(0.25))
    return nn.Sequential(*layers)


class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=True, batchnorm=True, widths=(32, 64, 128)):
        super().__init__()
        blocks, c_in = [], 3
        for width in widths:
            blocks.append(conv_block(c_in, width, dropout, batchnorm))
            c_in = width
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5) if dropout else nn.Identity(),
            nn.Linear(c_in, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
