"""Transformer model parts for the EN->BN translation model."""
import math

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # (B, L, d_model) -> (B, L, d_ff) -> (B, L, d_model)
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sin/cos pairs"

        pos = torch.arange(max_len).unsqueeze(1)                     # (max_len, 1)
        two_i = torch.arange(0, d_model, 2)                          # (d_model/2,)
        div = torch.exp(two_i * (-math.log(10000.0) / d_model))      # 1 / 10000^(2i/d)

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)                           # (max_len, d_model/2)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)                               # not trained, moves with .to(device)

    def forward(self, x):
        # x: (B, L, d_model); add the first L rows of the table
        L = x.size(1)
        return x + self.pe[:L]