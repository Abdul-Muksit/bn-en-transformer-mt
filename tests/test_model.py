import math

import torch
from src.dataset import BOS, PAD
from src.model import FeedForward, PositionalEncoding, EncoderLayer, DecoderLayer, TokenEmbedding, make_src_mask, make_tgt_mask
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
def test_encoder_layer_keeps_shape():
    layer = EncoderLayer(d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    x = torch.randn(2, 5, 64)
    src_mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)  # no padding: every key may be attended to
    assert layer(x, src_mask).shape == (2, 5, 64)


def test_encoder_layer_ignores_padding():
    torch.manual_seed(0)
    layer = EncoderLayer(d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    layer.eval()  # turn dropout off so both runs are deterministic

    x_short = torch.randn(1, 5, 64)
    mask_short = torch.ones(1, 1, 1, 5, dtype=torch.bool)

    # same 5 tokens followed by 2 random "padding" vectors that the mask hides
    x_long = torch.cat([x_short, torch.randn(1, 2, 64)], dim=1)
    mask_long = torch.tensor([True] * 5 + [False] * 2).view(1, 1, 1, 7)

    out_short = layer(x_short, mask_short)
    out_long = layer(x_long, mask_long)

    assert torch.allclose(out_long[:, :5], out_short, atol=1e-5)
def test_decoder_layer_keeps_shape():
    layer = DecoderLayer(d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    x = torch.randn(2, 5, 64)        # target side: B=2, L_tgt=5
    memory = torch.randn(2, 7, 64)   # encoder output: B=2, L_src=7
    src_mask = torch.ones(2, 1, 1, 7, dtype=torch.bool)                          # no source padding
    tgt_mask = torch.tril(torch.ones(5, 5, dtype=torch.bool)).view(1, 1, 5, 5)   # causal only
    assert layer(x, memory, src_mask, tgt_mask).shape == (2, 5, 64)
def test_decoder_layer_is_causal():
    torch.manual_seed(0)

    # 1. Create one DecoderLayer
    layer = DecoderLayer(
        d_model=64,
        n_heads=4,
        d_ff=128,
        dropout=0.1
    )
    layer.eval()
    memory=torch.randn(1,7,64)
    src_mask=torch.ones(1,1,1,7,dtype=torch.bool)
    L_tgt=6
    tgt_mask=torch.tril(torch.ones(L_tgt,L_tgt,dtype=torch.bool)).view(1,1,L_tgt,L_tgt)
    #tgt_mask=torch.ones(1,1,L_tgt,L_tgt,dtype=torch.bool)
    x1=torch.randn(1,6,64)
    x2=torch.cat([x1[:,:3,:],torch.randn(1,3,64)],dim=1)
    out1=layer(x1,memory,src_mask,tgt_mask)
    out2=layer(x2,memory,src_mask,tgt_mask)
    assert torch.allclose(out1[:,:3],out2[:,:3],atol=1e-5)
    assert not torch.allclose(out1[:,3:],out2[:,3:],atol=1e-5)
def test_src_mask_marks_padding():
    src = torch.tensor([[5, 8, 3, PAD, PAD],
                        [7, 2, 9, 4, 3]])
    mask = make_src_mask(src)
    assert mask.shape == (2, 1, 1, 5)
    assert mask.dtype == torch.bool
    expected = torch.tensor([[True, True, True, False, False],
                             [True, True, True, True, True]])
    assert torch.equal(mask[:, 0, 0], expected)


def test_tgt_mask_combines_causal_and_padding():
    tgt_in = torch.tensor([[BOS, 5, 6, PAD]])
    mask = make_tgt_mask(tgt_in)
    assert mask.shape == (1, 1, 4, 4)
    assert mask.dtype == torch.bool
    expected = torch.tensor([[True, False, False, False],   # BOS sees only itself
                             [True, True,  False, False],
                             [True, True,  True,  False],
                             [True, True,  True,  False]])  # PAD query sees 0..2, never the PAD key
    assert torch.equal(mask[0, 0], expected)


def test_tgt_mask_has_no_empty_rows():
    # an all-False row gives softmax over only -inf -> NaN
    tgt_in = torch.tensor([[BOS, 5, 6, 7, 8],
                           [BOS, 9, PAD, PAD, PAD]])
    mask = make_tgt_mask(tgt_in)
    assert mask.shape == (2, 1, 5, 5)
    assert mask.any(dim=-1).all()

def test_token_embedding_shape():
    emb = TokenEmbedding(vocab_size=100, d_model=64, padding_idx=PAD)
    ids = torch.tensor([[5, 8, 3, PAD],
                        [7, 2, 9, 4]])
    assert emb(ids).shape == (2, 4, 64)


def test_token_embedding_pad_row_is_zero_at_init():
    emb = TokenEmbedding(vocab_size=100, d_model=64, padding_idx=PAD)
    assert torch.all(emb.embedding.weight[PAD] == 0)
    out = emb(torch.tensor([[5, PAD]]))
    assert torch.all(out[0, 1] == 0)   # PAD position comes out as a zero vector


def test_token_embedding_scaled_std_is_about_one():
    torch.manual_seed(0)
    emb = TokenEmbedding(vocab_size=1000, d_model=512, padding_idx=PAD)
    ids = torch.arange(1, 1000).unsqueeze(0)   # every non-PAD id once
    std = emb(ids).std().item()
    assert 0.95 < std < 1.05