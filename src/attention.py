import math
import torch
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model%n_heads==0,"d_model must be divisible by n_heads"
        self.n_heads=n_heads
        self.d_model=d_model
        self.d_k=d_model//n_heads
        self.wq=nn.Linear(d_model,d_model)
        self.wk=nn.Linear(d_model,d_model)
        self.wv=nn.Linear(d_model,d_model)
        self.wo=nn.Linear(d_model,d_model)
        self.dropout=nn.Dropout(dropout)
    def split_heads(self,x):
        B,L,_=x.shape
        return x.view(B,L,self.n_heads,self.d_k).transpose(1,2)
    def forward(self,x_q,x_kv,mask=None):
        q=self.split_heads(self.wq(x_q))
        k=self.split_heads(self.wk(x_kv))
        v=self.split_heads(self.wv(x_kv))
        scores=q@k.transpose(-2,-1)/math.sqrt(self.d_k)
        if mask is not None:
            scores=scores.masked_fill(~mask,float('-inf'))
        weights=torch.softmax(scores,dim=-1)
        weights = self.dropout(weights)
        out=weights @ v
        B,_,L_q,_=out.shape
        out=out.transpose(1,2).contiguous().view(B,L_q,-1)
        return self.wo(out)