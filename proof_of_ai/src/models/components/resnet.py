""" Sound Patrol, 2025

This resnet was originally used for the v1 proof-of-human-service classifier.

It is now used as a jointly trained feature extractor, which we throw an attention layer on top of
"""

import pytorch_lightning as pl
import torch.nn as nn
from torchvision.models import resnet34


class ResnetFeatureExtractor(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.backbone = resnet34()

        # Change first conv layer to accept two-channel input (temporal and frequency melspectrograms)
        self.backbone.conv1 = nn.Conv2d(
            2, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Remove original FC layer
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        features = self.backbone(x)
        return features
