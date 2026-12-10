"""Transformer model parts for the EN->BN translation model."""
import math

import torch
import torch.nn as nn

from src.attention import MultiHeadAttention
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
class EncoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout):
        super().__init__()
        self.d_model=d_model
        self.n_heads=n_heads
        self.d_ff=d_ff
        self.attn=MultiHeadAttention(self.d_model,self.n_heads,dropout)
        self.ffn=FeedForward(self.d_model,self.d_ff,dropout)
        self.dropout=nn.Dropout(dropout)
        self.ln1=nn.LayerNorm(self.d_model)
        self.ln2=nn.LayerNorm(self.d_model)
    def forward(self,x,src_mask):
        h=self.ln1(x)
        x=x+self.dropout(self.attn(h,h,src_mask))

        x=x+self.dropout(self.ffn(self.ln2(x)))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn=MultiHeadAttention(d_model,n_heads,dropout)
        self.dropout=nn.Dropout(dropout)
        self.cross_attn=MultiHeadAttention(d_model,n_heads,dropout)
        self.ln1=nn.LayerNorm(d_model)
        self.ln2=nn.LayerNorm(d_model)
        self.ln3=nn.LayerNorm(d_model)
        self.ffn=FeedForward(d_model,d_ff,dropout)
    def forward(self, x,memory,src_mask,tgt_mask):
        # x: target-side input (B, L_tgt, d_model), memory: encoder output (B, L_src, d_model)
        h=self.ln1(x)            
        x=x+self.dropout(self.self_attn(h,h,tgt_mask))
        x=x+self.dropout(self.cross_attn(self.ln2(x),memory,src_mask))
        x=x+self.dropout(self.ffn(self.ln3(x)))
        return x


import torch
from src.dataset import PAD
def make_src_mask(src):
    src_mask=(src!=PAD)[:,None,None,:]
    return src_mask
def make_tgt_mask(tgt_in):
    tgt_padding=(tgt_in!=PAD)[:,None,None,:]
    L=tgt_in.size(1)
    causal_mask=torch.tril(torch.ones(L,L,dtype=torch.bool,device=tgt_in.device)).view(1,1,L,L)
    tgt_mask=causal_mask & tgt_padding
    return tgt_mask
class TokenEmbedding(nn.Module):
    def __init__(self,vocab_size,d_model,padding_idx=0):
        super().__init__()
        self.d_model=d_model
        self.embedding=nn.Embedding(vocab_size,d_model,padding_idx=padding_idx)
        # small init so that after * sqrt(d_model) each coordinate has std ~1
        nn.init.normal_(self.embedding.weight,mean=0.0,std=d_model**-0.5)
        # normal_ overwrote the PAD row, so zero it again at init
        # (the tied output projection will still update it during training)
        with torch.no_grad():
            self.embedding.weight[padding_idx].zero_()
    def forward(self,token_ids):
        # (B, L) -> (B, L, d_model)
        return self.embedding(token_ids)*math.sqrt(self.d_model)
class Encoder(nn.Module):
    def __init__(self,n_layers,d_model,n_heads,d_ff,dropout):
        super().__init__()
        self.layers=nn.ModuleList([EncoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(n_layers)])
        self.norm=nn.LayerNorm(d_model)
    def forward(self,x,src_mask):
        for layer in self.layers:
            x=layer(x,src_mask)
        x=self.norm(x)
        return x
class Decoder(nn.Module):
    def __init__(self,n_layers,d_model,n_heads,d_ff,dropout):
        super().__init__()
        self.layers=nn.ModuleList([DecoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(n_layers)])
        self.norm=nn.LayerNorm(d_model)
    def forward(self,x,memory,src_mask,tgt_mask):
        for layer in self.layers:
            x=layer(x,memory,src_mask,tgt_mask)
        x=self.norm(x)
        return x
class Transformer(nn.Module):
    def __init__(self,vocab_size,d_model,n_layers,n_heads,d_ff,dropout,max_len=512):
        super().__init__()
        self.embed=TokenEmbedding(vocab_size,d_model,padding_idx=PAD)   # shared by source and target
        self.pe=PositionalEncoding(d_model,max_len)
        self.dropout=nn.Dropout(dropout)                                # the only dropout on embedding + PE
        self.encoder=Encoder(n_layers=n_layers,d_model=d_model,n_heads=n_heads,d_ff=d_ff,dropout=dropout)
        self.decoder=Decoder(n_layers=n_layers,d_model=d_model,n_heads=n_heads,d_ff=d_ff,dropout=dropout)
        self.out_proj=nn.Linear(d_model,vocab_size,bias=False)
        self.out_proj.weight=self.embed.embedding.weight                # weight tying (same Parameter object)
    def embed_tokens(self,ids):
        # (B, L) -> (B, L, d_model): scaled embedding + positional encoding, then dropout once
        return self.dropout(self.pe(self.embed(ids)))
    def encode(self,src):
        src_mask=make_src_mask(src)
        memory=self.encoder(self.embed_tokens(src),src_mask)
        return memory,src_mask
    def decode(self,tgt_in,memory,src_mask):
        tgt_mask=make_tgt_mask(tgt_in)
        h=self.decoder(self.embed_tokens(tgt_in),memory,src_mask=src_mask,tgt_mask=tgt_mask)
        return self.out_proj(h)                                         # (B, L_tgt, vocab)
    def forward(self,src,tgt_in):
        memory,src_mask=self.encode(src)
        return self.decode(tgt_in,memory,src_mask)