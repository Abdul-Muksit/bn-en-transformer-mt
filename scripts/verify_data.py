"""
verify_data.py   (notebook cells 38, 37, 40)

Run from the repo root:  python scripts/verify_data.py
"""
import sys
import numpy as np
import torch
from pathlib import Path
from datasets import load_from_disk

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
from src.dataset import TranslationDataset

MAX_LEN = 192

# ---- Cell 38 ----
heldout = load_from_disk(str(P / "artifacts" / "BanglaNMT_short_heldout"))

train_new = load_from_disk(
    str(P / "artifacts" / "BanglaNMT_tokenized_train_no_short_heldout")
)

# ---- Dataset size verification ----

print("Held-out pairs:", len(heldout))
print("Remaining train pairs:", len(train_new))
print("Total:", len(heldout) + len(train_new))

assert len(heldout) == 1000
assert len(train_new) == 2_176_739
assert len(heldout) + len(train_new) == 2_177_739

# ---- Independent EN leakage check ----

heldout_en = set(heldout["en"])
en_overlap = heldout_en.intersection(train_new["en"])

print("EN overlap:", len(en_overlap))
assert len(en_overlap) == 0

# ---- Independent BN leakage check ----

heldout_bn = set(heldout["bn"])
bn_overlap = heldout_bn.intersection(train_new["bn"])

print("BN overlap:", len(bn_overlap))
assert len(bn_overlap) == 0

print("\nAll independent checks passed.")

# ---- Cells 34, 36: rebuild the notebook variables from the saved arrays ----
z = np.load(P / "artifacts" / f"subsets_maxlen{MAX_LEN}.npz")
src_len, tgt_len, is_long = z["src_len"], z["tgt_len"], z["is_long"]
v2s_indices, v2n_indices = z["v2s_indices"], z["v2n_indices"]
valid_length = np.maximum(src_len, tgt_len) + 1 <= MAX_LEN

train_v2s = TranslationDataset(train_new.select_columns(["src_ids", "trgt_ids"]), v2s_indices)
train_v2n = TranslationDataset(train_new.select_columns(["src_ids", "trgt_ids"]), v2n_indices)

# ---- Cell 37 ----
print("v2-S samples:", len(train_v2s))
print("v2-N samples:", len(train_v2n))

src, tgt = train_v2s[0]

print("\nSource shape:", src.shape)
print("Target shape:", tgt.shape)

print("\nSource tokens:", src.tolist())
print("Target tokens:", tgt.tolist())

assert len(train_v2s) == valid_length.sum()
assert len(train_v2n) == (valid_length & is_long).sum()

assert max(len(src), len(tgt)) + 1 <= MAX_LEN

print("\nDataset verification passed!")

# ---- Cell 40 ----
rng = np.random.default_rng(0)
N_CHECK = 10_000
VOCAB_SIZE = 32000
RESERVED_IDS = {0, 2, 3}  # pad, bos, eos must never appear in raw ids

# Length of every sample, in the same order as the Dataset
# (position k in the Dataset <-> row v2s_indices[k] in train_new)
lengths_for_dataset = (np.maximum(src_len, tgt_len) + 1)[v2s_indices]

# Check 1: random samples taken from the Dataset itself
positions = rng.choice(len(train_v2s), size=N_CHECK, replace=False)

for pos in positions:
    src, tgt = train_v2s[int(pos)]

    # dtype and length limit
    assert src.dtype == torch.long and tgt.dtype == torch.long
    assert max(len(src), len(tgt)) + 1 <= MAX_LEN

    # length array is aligned with the Dataset (needed by the sampler)
    assert max(len(src), len(tgt)) + 1 == lengths_for_dataset[int(pos)]

    # ids are valid
    ids = set(src.tolist()) | set(tgt.tolist())
    assert not (ids & RESERVED_IDS)
    assert max(ids, default=0) < VOCAB_SIZE

print("Check 1 passed: kept samples are valid and aligned")

# Check 2: rows that were dropped really exceed the length limit
excluded = np.flatnonzero(~valid_length)
print("Excluded rows:", len(excluded))

for i in excluded:
    row = train_new[int(i)]
    assert max(len(row["src_ids"]), len(row["trgt_ids"])) + 1 > MAX_LEN

print("Check 2 passed: all excluded rows are longer than MAX_LEN")

# Check 3: sizes agree with the numbers measured earlier
assert len(train_v2s) == 2_173_137
assert len(train_new) - len(train_v2s) == len(excluded)

print("\nDataset checks passed!")