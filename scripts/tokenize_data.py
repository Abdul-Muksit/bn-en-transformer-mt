"""
tokenize_data.py   (notebook cell 5)

Adds src_ids / trgt_ids to every split of BanglaNMT_final. BOS/EOS are NOT added here.
Run from the repo root:  python scripts/tokenize_data.py
"""
import numpy as np
import sentencepiece as spm
from pathlib import Path
from datasets import load_from_disk

P = Path(__file__).resolve().parents[1]
assert not (P / "artifacts" / "BanglaNMT_tokenized").exists(), "Output folder already exists"

sp = spm.SentencePieceProcessor(model_file=str(P / "tokenizer" / "spm_bpe_32k.model"))
ds = load_from_disk(str(P / "artifacts" / "BanglaNMT_final"))


def tokenize(batch):
    batch['src_ids']=sp.encode(batch['en'])
    batch['trgt_ids']=sp.encode(batch['bn'])
    return batch


ds = ds.map(tokenize, batched=True, batch_size=10_000, desc="Tokenizing")

# ---- Length statistics on the training set ----
train = ds["train"]
src_len=np.array([len(i) for i in train['src_ids']])
tgt_len=np.array([len(i) for i in train['trgt_ids']])
is_long=np.array(train['is_long'])


for name,arr in [("src (EN)", src_len), ("tgt (BN)", tgt_len)]:
    p=np.percentile(arr,[50,95,99,99.9])
    print(f"{name}: mean = {arr.mean():.1f} | p50/p95/p99/p99.9 = {p} | max = {arr.max()}")


# ---- Token budget: v2-S (all pairs) vs v2-N (long pairs only) ---
tok_all = src_len.sum() + tgt_len.sum()
tok_long = src_len[is_long].sum() + tgt_len[is_long].sum()
tok_short = tok_all - tok_long
print()
print(f"v2-S: {len(train)} pairs, {tok_all:,} tokens (src+tgt)")
print(f"v2-N: {int(is_long.sum())} pairs, {tok_long:,} tokens (src+tgt)")
print(f"Short pairs: {(~is_long).mean() * 100:.1f}% of pairs, {tok_short / tok_all * 100:.1f}% of tokens")

# ---- Save tokenized data ----
ds.save_to_disk(str(P / "artifacts" / "BanglaNMT_tokenized"))
print("Saved: BanglaNMT_tokenized")