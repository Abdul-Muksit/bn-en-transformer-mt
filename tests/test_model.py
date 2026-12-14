#test_model.py
#D:\MyProjects\Build MachineTranslation Project\bn-en-transformer-mt\tests\test_model.py
import math

import torch
from src.dataset import BOS, PAD
from src.model import Decoder, Encoder, FeedForward, PositionalEncoding, EncoderLayer, DecoderLayer, TokenEmbedding, Transformer, make_src_mask, make_tgt_mask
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
def test_decoder_keeps_shape():
    dec = Decoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    x = torch.randn(2, 5, 64)        # L_tgt = 5
    memory = torch.randn(2, 7, 64)   # L_src = 7
    src_mask = torch.ones(2, 1, 1, 7, dtype=torch.bool)
    tgt_mask = torch.tril(torch.ones(5, 5, dtype=torch.bool)).view(1, 1, 5, 5)
    assert dec(x, memory, src_mask, tgt_mask).shape == (2, 5, 64)


def test_decoder_param_count():
    dec = Decoder(n_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1)
    # 6 x 4,204,032 (DecoderLayer) + 1,024 (final LayerNorm)
    assert sum(p.numel() for p in dec.parameters()) == 25_225_216


def test_decoder_is_causal():
    torch.manual_seed(0)
    dec = Decoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    dec.eval()
    memory = torch.randn(1, 7, 64)
    src_mask = torch.ones(1, 1, 1, 7, dtype=torch.bool)
    tgt_mask = make_tgt_mask(torch.tensor([[BOS, 5, 6, 7, 8, 9]]))   # no PAD -> pure causal
    x1 = torch.randn(1, 6, 64)
    x2 = torch.cat([x1[:, :3], torch.randn(1, 3, 64)], dim=1)       # same past, different future
    out1 = dec(x1, memory, src_mask, tgt_mask)
    out2 = dec(x2, memory, src_mask, tgt_mask)
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5)
    assert not torch.allclose(out1[:, 3:], out2[:, 3:], atol=1e-5)
def test_encoder_keeps_shape():
    enc = Encoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    x = torch.randn(2, 7, 64)
    src_mask = torch.ones(2, 1, 1, 7, dtype=torch.bool)
    assert enc(x, src_mask).shape == (2, 7, 64)


def test_encoder_param_count():
    enc = Encoder(n_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1)
    # 6 x 3,152,384 (EncoderLayer) + 1,024 (final LayerNorm)
    assert sum(p.numel() for p in enc.parameters()) == 18_915_328


def test_encoder_ignores_padding():
    torch.manual_seed(0)
    enc = Encoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    enc.eval()
    src_short = torch.tensor([[5, 8, 3, 4, 6]])
    src_long = torch.tensor([[5, 8, 3, 4, 6, PAD, PAD]])
    x_short = torch.randn(1, 5, 64)
    x_long = torch.cat([x_short, torch.randn(1, 2, 64)], dim=1)   # 2 random "padding" vectors
    out_short = enc(x_short, make_src_mask(src_short))
    out_long = enc(x_long, make_src_mask(src_long))
    assert torch.allclose(out_long[:, :5], out_short, atol=1e-5)

def test_encoder_final_norm_applied():
    torch.manual_seed(0)
    enc = Encoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    enc.eval()
    x = torch.randn(2, 6, 64) * 50 + 7   # large scale and offset on purpose
    src_mask = torch.ones(2, 1, 1, 6, dtype=torch.bool)
    out = enc(x, src_mask)
    assert out.mean(-1).abs().max() < 1e-4
    assert (out.std(-1, unbiased=False) - 1).abs().max() < 1e-2


def test_decoder_final_norm_applied():
    torch.manual_seed(0)
    dec = Decoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    dec.eval()
    x = torch.randn(2, 6, 64) * 50 + 7
    memory = torch.randn(2, 4, 64)
    src_mask = torch.ones(2, 1, 1, 4, dtype=torch.bool)
    tgt_mask = make_tgt_mask(torch.tensor([[BOS, 5, 6, 7, 8, 9]] * 2))
    out = dec(x, memory, src_mask, tgt_mask)
    assert out.mean(-1).abs().max() < 1e-4
    assert (out.std(-1, unbiased=False) - 1).abs().max() < 1e-2


def test_decoder_cross_attention_ignores_padded_memory():
    torch.manual_seed(0)
    dec = Decoder(n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.1)
    dec.eval()
    src_mask = make_src_mask(torch.tensor([[5, 6, 7, PAD, PAD]]))
    tgt_mask = make_tgt_mask(torch.tensor([[BOS, 5, 6, 7]]))
    x = torch.randn(1, 4, 64)
    memory = torch.randn(1, 5, 64)
    memory_pad_changed = memory.clone()
    memory_pad_changed[:, 3:] = torch.randn(1, 2, 64) * 5    # only PAD positions
    memory_real_changed = memory.clone()
    memory_real_changed[:, :3] = torch.randn(1, 3, 64)       # real positions
    base = dec(x, memory, src_mask, tgt_mask)
    out_pad = dec(x, memory_pad_changed, src_mask, tgt_mask)
    out_real = dec(x, memory_real_changed, src_mask, tgt_mask)
    assert torch.allclose(base, out_pad, atol=1e-5)        # PAD memory is ignored
    assert not torch.allclose(base, out_real, atol=1e-5)   # real memory is used
# ---------- Transformer tests ----------
def build_transformer(dropout=0.1):
    torch.manual_seed(0)
    return Transformer(vocab_size=100, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=dropout).eval()


def test_transformer_output_shape():
    model = build_transformer()
    src = torch.tensor([[5, 6, 7, 8, 9, 10, 11], [5, 6, 7, PAD, PAD, PAD, PAD]])
    tgt_in = torch.tensor([[BOS, 5, 6, 7, 8], [BOS, 5, PAD, PAD, PAD]])
    with torch.no_grad():
        logits = model(src, tgt_in)
    assert logits.shape == (2, 5, 100)   # (B, L_tgt, vocab), L_tgt != L_src


def test_transformer_weight_tying():
    model = build_transformer()

    # Both layers must reference the exact same Parameter.
    shared_weight = model.embed.embedding.weight
    assert model.out_proj.weight is shared_weight

    # The shared Parameter should appear only once.
    params = list(model.parameters())
    assert sum(p is shared_weight for p in params) == 1


def test_transformer_tie_survives_gradient_update():
    # a gradient step must change the one shared tensor, and both names must see it
    model = build_transformer(dropout=0.0)
    model.train()
    src = torch.tensor([[5, 6, 7]])
    tgt_in = torch.tensor([[BOS, 5, 6]])
    tgt_out = torch.tensor([[5, 6, 7]])
    before = model.embed.embedding.weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(model(src, tgt_in).view(-1, 100), tgt_out.view(-1))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= 0.1 * p.grad
    assert not torch.equal(before, model.embed.embedding.weight)
    assert torch.equal(model.out_proj.weight, model.embed.embedding.weight)


def test_transformer_source_padding_invariance():
    model = build_transformer()
    src_short = torch.tensor([[5, 6, 7, 8]])
    src_pad = torch.tensor([[5, 6, 7, 8, PAD, PAD, PAD]])
    tgt_in = torch.tensor([[BOS, 5, 6, 7]])
    with torch.no_grad():
        out_short = model(src_short, tgt_in)
        out_pad = model(src_pad, tgt_in)
    assert torch.allclose(out_short, out_pad, atol=1e-5)


def test_transformer_target_causality():
    model = build_transformer()
    src = torch.tensor([[5, 6, 7, 8]])
    tgt_a = torch.tensor([[BOS, 5, 6, 7, 8, 9]])
    tgt_b = torch.tensor([[BOS, 5, 6, 20, 21, 22]])   # same first 3 tokens, different future
    with torch.no_grad():
        out_a = model(src, tgt_a)
        out_b = model(src, tgt_b)
    assert torch.allclose(out_a[:, :3], out_b[:, :3], atol=1e-5)
    assert not torch.allclose(out_a[:, 3:], out_b[:, 3:], atol=1e-5)


def test_transformer_encode_decode_equals_forward():
    model = build_transformer()
    src = torch.tensor([[5, 6, 7, 8, PAD]])
    tgt_in = torch.tensor([[BOS, 5, 6]])
    with torch.no_grad():
        full = model(src, tgt_in)
        memory, src_mask = model.encode(src)
        split = model.decode(tgt_in, memory, src_mask)
    assert torch.allclose(full, split, atol=1e-6)


def test_transformer_incremental_decode_matches_full():
    # beam search will call decode on growing prefixes; each prefix must agree with the full pass
    model = build_transformer()
    src = torch.tensor([[5, 6, 7, 8]])
    tgt_in = torch.tensor([[BOS, 5, 6, 7, 8]])
    with torch.no_grad():
        memory, src_mask = model.encode(src)
        full = model.decode(tgt_in, memory, src_mask)
        for k in range(1, 6):
            prefix = model.decode(tgt_in[:, :k], memory, src_mask)
            assert torch.allclose(prefix[:, -1], full[:, k - 1], atol=1e-5)


def test_transformer_dropout_active_in_train_mode_only():
    model = build_transformer(dropout=0.5)
    src = torch.tensor([[5, 6, 7, 8]])
    tgt_in = torch.tensor([[BOS, 5, 6]])
    with torch.no_grad():
        e1, e2 = model(src, tgt_in), model(src, tgt_in)
        model.train()
        t1, t2 = model(src, tgt_in), model(src, tgt_in)
    assert torch.equal(e1, e2)          # eval: deterministic
    assert not torch.equal(t1, t2)      # train: random masks differ