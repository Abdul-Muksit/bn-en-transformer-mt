import math

import torch

from src.model import FeedForward, PositionalEncoding


def test_feedforward_keeps_shape():
    ffn = FeedForward(d_model=512, d_ff=2048, dropout=0.0)
    x = torch.randn(2, 5, 512)
    assert ffn(x).shape == (2, 5, 512)


def test_positional_encoding_position_zero():
    pe = PositionalEncoding(d_model=8, max_len=10)
    row0 = pe.pe[0]
    assert torch.allclose(row0[0::2], torch.zeros(4))  # sin(0) = 0
    assert torch.allclose(row0[1::2], torch.ones(4))   # cos(0) = 1


def test_positional_encoding_small_table_by_hand():
    # d = 4: the divisors are 1 and 100
    pe = PositionalEncoding(d_model=4, max_len=3).pe
    expected = torch.tensor([
        [0.0, 1.0, 0.0, 1.0],
        [math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)],
        [math.sin(2), math.cos(2), math.sin(0.02), math.cos(0.02)],
    ])
    assert torch.allclose(pe, expected, atol=1e-6)


def test_positional_encoding_adds_first_L_rows():
    pe = PositionalEncoding(d_model=8, max_len=10)
    x = torch.zeros(2, 5, 8)
    out = pe(x)
    assert out.shape == (2, 5, 8)
    assert torch.allclose(out[0], pe.pe[:5])
    assert torch.allclose(out[1], pe.pe[:5])