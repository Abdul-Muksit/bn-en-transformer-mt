import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
# Make the project root importable when this file is run from scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset import load_subset, collate_fn, PAD, BOS, EOS
from src.model import Transformer
# 1. Select 32 short tokenized sentence pairs
dataset, src_lengths, tgt_lengths = load_subset("v2s", max_len=192)
valid_indices = np.flatnonzero((src_lengths < 40) & (tgt_lengths < 40))
selected = np.random.default_rng(42).choice(valid_indices, size=32, replace=False)
batch = [dataset[int(i)] for i in selected]
# 2. Prepare the batch
src, tgt_in, tgt_out = collate_fn(batch)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
# 3. Create the model
model = Transformer(
    vocab_size=32000,
    d_model=512,
    n_layers=6,
    n_heads=8,
    d_ff=2048,
    dropout=0.0,
).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=PAD)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.98))
V = 32000
# 4. Check initial loss
model.eval()
with torch.no_grad():
    initial_loss = criterion(model(src, tgt_in).reshape(-1, V), tgt_out.reshape(-1))
print(f"Device: {device} | Initial loss: {initial_loss.item():.6f}")
# 5. Train on the same 32 pairs
model.train()
for step in range(1, 501):
    optimizer.zero_grad()
    logits = model(src, tgt_in)
    loss = criterion(logits.reshape(-1, V), tgt_out.reshape(-1))
    loss.backward()
    optimizer.step()
    if step % 25 == 0:
        print(f"Step {step:3d} | Loss: {loss.item():.6f}")
# 6. Greedy-decode the same 32 source sentences
model.eval()
exact_matches = 0
for i in range(32):
    src_i = src[i:i + 1]
    with torch.no_grad():
        memory, src_mask = model.encode(src_i)
        ys = torch.tensor([[BOS]], device=device)
        for _ in range(40):
            logits = model.decode(ys, memory, src_mask)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            if next_token.item() == EOS:
                break
    generated = ys[0, 1:].tolist()
    if generated and generated[-1] == EOS:
        generated = generated[:-1]
    original = batch[i][1].tolist()
    exact_matches += (generated == original)
print(f"Exact matches: {exact_matches}/32")
