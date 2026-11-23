"""
build_subsets.py   (notebook cells 32, 34, 36, 41)

Builds the v2-S / v2-N subsets as index arrays and saves them with the token lengths.
Run from the repo root:  python scripts/build_subsets.py
"""
import numpy as np
from pathlib import Path
from datasets import load_from_disk

P = Path(__file__).resolve().parents[1]
MAX_LEN = 192

out_file = P / "artifacts" / f"subsets_maxlen{MAX_LEN}.npz"
assert not out_file.exists(), "Output already exists"

# ---- Cell 32 ----
train_new = load_from_disk(
    str(P / "artifacts" / "BanglaNMT_tokenized_train_no_short_heldout")
)

print("Total training pairs:", len(train_new))
print("Columns:", train_new.column_names)

# ---- Cell 34 ----
src_len=np.array([len(i) for i in train_new['src_ids']])
tgt_len=np.array([len(i) for i in train_new['trgt_ids']])
valid_length=np.maximum(src_len,tgt_len)+1<=MAX_LEN
is_long=np.array(train_new['is_long'])

# ---- Cell 36 ----
v2s_indices=np.flatnonzero(valid_length)
v2n_indices=np.flatnonzero(valid_length & is_long)

# ---- Cell 41 ----
lengths_v2s = np.maximum(
    src_len[v2s_indices],
    tgt_len[v2s_indices]
) + 1

lengths_v2n = np.maximum(
    src_len[v2n_indices],
    tgt_len[v2n_indices]
) + 1
print("v2s:", len(lengths_v2s))
print("v2n:", len(lengths_v2n))

print("v2s max length:", lengths_v2s.max())
print("v2n max length:", lengths_v2n.max())

assert len(lengths_v2s) == valid_length.sum()
assert len(lengths_v2n) == (valid_length & is_long).sum()

assert np.all(lengths_v2s <= MAX_LEN)
assert np.all(lengths_v2n <= MAX_LEN)

if MAX_LEN == 192:   # numbers verified in the notebook
    assert len(train_new) == 2_176_739
    assert len(v2s_indices) == 2_173_137
    assert len(v2n_indices) == 1_317_277

np.savez(
    out_file,
    src_len=src_len, tgt_len=tgt_len, is_long=is_long,
    v2s_indices=v2s_indices, v2n_indices=v2n_indices,
    lengths_v2s=lengths_v2s, lengths_v2n=lengths_v2n,
)
print("Saved:", out_file)