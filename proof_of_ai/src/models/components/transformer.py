"""Sound Patrol, 2025

A self attention layer(s) that we stack on top of resnet-derived temporal audio features.

Includes task-specific heads for binary classification and model type prediction.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # shape (1, max_len, d_model)

    def forward(self, x):
        # x: (B, T, D)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerAggregator(nn.Module):
    def __init__(
        self,
        input_dim,
        num_layers,
        max_len,
        num_model_types,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        self.pos_encoder = PositionalEncoding(
            input_dim, dropout=dropout, max_len=max_len
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.fc_binary = nn.Linear(input_dim, 2)
        self.fc_model_type = nn.Linear(input_dim, num_model_types)

    def forward(self, x):
        # x: (B, T, D)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        # Use mean pooling over the sequence
        x = x.mean(dim=1)
        return self.fc_binary(x), self.fc_model_type(x)
