"""
make_short_heldout.py

Splits off 1,000 short pairs (with globally unique EN and BN strings) from the
tokenized training set as a held-out set for evaluating short-sentence translation.
Output: artifacts/BanglaNMT_short_heldout, artifacts/BanglaNMT_tokenized_train_no_short_heldout

Run from the repo root:  python scripts/make_short_heldout.py
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from datasets import load_from_disk


# Configuration
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"

INPUT_DIR = ARTIFACTS_DIR / "BanglaNMT_tokenized"
HELDOUT_DIR = ARTIFACTS_DIR / "BanglaNMT_short_heldout"
TRAIN_DIR = ARTIFACTS_DIR / "BanglaNMT_tokenized_train_no_short_heldout"

N_HELDOUT = 1000
SEED = 42

indices_file = ARTIFACTS_DIR / "short_heldout_v2s_indices_seed42.npy"
metadata_file = ARTIFACTS_DIR / "short_heldout_metadata.json"


# Prevent overwriting existing outputs
outputs = [HELDOUT_DIR, TRAIN_DIR, indices_file, metadata_file]

if any(p.exists() for p in outputs):
    raise FileExistsError("Output already exists. Check before running.")


# Load dataset
train = load_from_disk(str(INPUT_DIR))["train"]
print("Original pairs:", len(train))


# Find eligible short pairs
is_long = np.asarray(train["is_long"], dtype=bool)

en_unique = ~pd.Series(train["en"]).duplicated(keep=False).to_numpy()
bn_unique = ~pd.Series(train["bn"]).duplicated(keep=False).to_numpy()

pool = np.flatnonzero(~is_long & en_unique & bn_unique)

print("Long pairs:", is_long.sum())
print("Short pairs:", (~is_long).sum())
print("Eligible pool:", len(pool))

if len(pool) < max(5000, N_HELDOUT):
    raise ValueError("Eligible pool is too small.")


# Reproducible sampling
selected_indices = np.sort(
    np.random.default_rng(SEED).choice(
        pool, size=N_HELDOUT, replace=False
    )
)

print("Selected held-out pairs:", len(selected_indices))


# Create held-out dataset
heldout = train.select(
    selected_indices.tolist()
).select_columns(["en", "bn"])


# Create reduced training dataset
keep = np.ones(len(train), dtype=bool)
keep[selected_indices] = False

train_new = train.select(np.flatnonzero(keep).tolist())


# Verify
assert len(heldout) == N_HELDOUT
assert not is_long[selected_indices].any()
assert en_unique[selected_indices].all()
assert bn_unique[selected_indices].all()
assert len(train_new) + len(heldout) == len(train)

print("Dataset size verification: passed")
print("Exact EN/BN leakage check: passed")


# Word-count distribution
en_words = np.array([len(s.split()) for s in heldout["en"]])
bn_words = np.array([len(s.split()) for s in heldout["bn"]])

for name, lengths in [("English", en_words), ("Bangla", bn_words)]:
    print(f"\n{name}:")
    for n in range(5):
        print(f"{n} words:", (lengths == n).sum())
    print("5+ words:", (lengths >= 5).sum())


# Pair-level composition
both_short = (en_words < 5) & (bn_words < 5)
only_en_short = (en_words < 5) & (bn_words >= 5)
only_bn_short = (en_words >= 5) & (bn_words < 5)

print("\nPair-level composition:")
print("Both sides <5:", both_short.sum())
print("Only EN <5:", only_en_short.sum())
print("Only BN <5:", only_bn_short.sum())

assert both_short.sum() + only_en_short.sum() + only_bn_short.sum() == N_HELDOUT


# Inspect 20 random pairs
sample_indices = np.random.default_rng(SEED + 1).choice(
    len(heldout), size=min(20, len(heldout)), replace=False
)

for n, idx in enumerate(sample_indices, 1):
    row = heldout[int(idx)]
    print(f"\nPair {n}")
    print(f"EN ({len(row['en'].split())} words): {row['en']}")
    print(f"BN ({len(row['bn'].split())} words): {row['bn']}")
    print("-" * 60)


# Save datasets
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

heldout.save_to_disk(str(HELDOUT_DIR))
train_new.save_to_disk(str(TRAIN_DIR))

np.save(indices_file, selected_indices)


# Save metadata
metadata = {
    "source_dataset": "BanglaNMT_tokenized",
    "heldout_size": N_HELDOUT,
    "seed": SEED,
    "eligible_pool_size": len(pool),
    "original_train_size": len(train),
    "remaining_train_size": len(train_new),
    "selection_rule": "Short pair + globally unique English and Bangla strings"
}

with open(metadata_file, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


print("\nHELD-OUT CREATION COMPLETED")
print("Heldout:", HELDOUT_DIR)
print("Reduced training:", TRAIN_DIR)
print("Indices and metadata saved.")
