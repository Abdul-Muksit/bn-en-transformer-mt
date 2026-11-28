import torch
import torch.nn.functional as F

from src.attention import MultiHeadAttention


def test_attention_shape_with_different_lengths():
    mha = MultiHeadAttention(d_model=512, n_heads=8, dropout=0.0)
    x_q = torch.randn(2, 5, 512)
    x_kv = torch.randn(2, 7, 512)
    assert mha(x_q, x_kv).shape == (2, 5, 512)


def test_attention_matches_pytorch_reference():
    torch.manual_seed(0)
    mha = MultiHeadAttention(d_model=64, n_heads=4, dropout=0.0)
    x_q, x_kv = torch.randn(2, 5, 64), torch.randn(2, 7, 64)

    mask = torch.ones(2, 1, 1, 7, dtype=torch.bool)
    mask[1, :, :, 5:] = False  # the last two keys of sample 1 are padding

    q = mha.split_heads(mha.wq(x_q))
    k = mha.split_heads(mha.wk(x_kv))
    v = mha.split_heads(mha.wv(x_kv))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = mha.wo(ref.transpose(1, 2).reshape(2, 5, 64))

    assert torch.allclose(mha(x_q, x_kv, mask), ref, atol=1e-5)
