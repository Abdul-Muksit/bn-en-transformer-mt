"""
measure_padding.py   (notebook cells 43-47, 49-53, using the final sampler class)

Runs TokenBudgetBatchSampler on the real v2-S lengths for several bucket sizes.
Run from the repo root:  python scripts/measure_padding.py
"""
import sys
import time
import numpy as np
from pathlib import Path

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
from src.dataset import load_subset
from src.sampler import TokenBudgetBatchSampler

MAX_LEN = 192
TOKEN_BUDGET = 2048
SEED = 42

train_v2s, src_lengths_v2s, tgt_lengths_v2s = load_subset("v2s", MAX_LEN)

# ---- Cell 43 ----
single_costs = (
    src_lengths_v2s + tgt_lengths_v2s + 2
)

print("Maximum single-sample cost:", single_costs.max())
print("Samples exceeding budget:", (single_costs > TOKEN_BUDGET).sum())

# ---- Cell 49 (first half) ----
actual_tokens = np.sum(
    src_lengths_v2s + tgt_lengths_v2s + 2
)

for BUCKET_SIZE in [2048, 20_000, 100_000]:

    print(f"\n{'=' * 60}\nBUCKET_SIZE = {BUCKET_SIZE}")

    sampler = TokenBudgetBatchSampler(
        src_lengths=src_lengths_v2s,
        tgt_lengths=tgt_lengths_v2s,
        token_budget=TOKEN_BUDGET,
        bucket_size=BUCKET_SIZE,
        seed=SEED
    )

    start = time.time()
    batches = list(sampler)
    print("Build time (seconds):", round(time.time() - start, 1))

    # ---- Cell 46 ----
    batch_costs = []

    for batch in batches:

        max_src = src_lengths_v2s[batch].max()
        max_tgt = tgt_lengths_v2s[batch].max()

        cost = len(batch) * (max_src + max_tgt + 2)

        batch_costs.append(cost)

    print("Number of batches:", len(batches))
    print("Maximum batch cost:", max(batch_costs))
    print("Token budget:", TOKEN_BUDGET)

    assert max(batch_costs) <= TOKEN_BUDGET

    # ---- Cell 47 ----
    flat_indices = [
        idx
        for batch in batches
        for idx in batch
    ]

    print("Expected samples:", len(train_v2s))
    print("Total indices:", len(flat_indices))
    print("Unique indices:", len(set(flat_indices)))
    print("Duplicates:", len(flat_indices) - len(set(flat_indices)))

    assert len(flat_indices) == len(train_v2s)
    assert len(set(flat_indices)) == len(train_v2s)

    assert np.array_equal(
        np.sort(flat_indices),
        np.arange(len(train_v2s))
    )

    # ---- Determinism: same seed and epoch must give the same batches ----
    sampler_again = TokenBudgetBatchSampler(
        src_lengths_v2s, tgt_lengths_v2s, TOKEN_BUDGET, BUCKET_SIZE, SEED
    )
    assert list(sampler_again) == batches

    # ---- Cell 49 (second half) ----
    padded_tokens = sum(batch_costs)

    padding_ratio = 1 - actual_tokens / padded_tokens

    print("Actual tokens:", actual_tokens)
    print("Padded tokens:", padded_tokens)
    print("Padding percentage:", padding_ratio * 100)

    # ---- Cells 41 (chunks) and 52-53: same chunks, but WITHOUT sorting ----
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(train_v2s))
    chunks = [indices[i:i + BUCKET_SIZE] for i in range(0, len(indices), BUCKET_SIZE)]

    batches_random_fair = []

    for chunk in chunks:

        current_batch = []
        max_src = 0
        max_tgt = 0

        for idx in chunk:

            src_i = src_lengths_v2s[idx]
            tgt_i = tgt_lengths_v2s[idx]

            new_max_src = max(max_src, src_i)
            new_max_tgt = max(max_tgt, tgt_i)

            new_bs = len(current_batch) + 1

            cost = new_bs * (new_max_src + new_max_tgt + 2)

            if current_batch and cost > TOKEN_BUDGET:

                batches_random_fair.append(current_batch)

                current_batch = [int(idx)]
                max_src = src_i
                max_tgt = tgt_i

            else:

                current_batch.append(int(idx))
                max_src = new_max_src
                max_tgt = new_max_tgt

        if current_batch:
            batches_random_fair.append(current_batch)

    random_fair_costs = []

    for batch in batches_random_fair:

        cost = len(batch) * (
            src_lengths_v2s[batch].max()
            + tgt_lengths_v2s[batch].max()
            + 2
        )

        random_fair_costs.append(cost)

    random_fair_padded = sum(random_fair_costs)

    random_fair_ratio = 1 - actual_tokens / random_fair_padded

    print("Random (unsorted) batches:", len(batches_random_fair))
    print("Random (unsorted) padding percentage:", random_fair_ratio * 100)
    print("Bucketed padding percentage:", padding_ratio * 100)