"""Token-budget batch sampler (yields lists of dataset positions)."""
import numpy as np
from torch.utils.data import Sampler


class TokenBudgetBatchSampler(Sampler[list[int]]):

    def __init__(self, src_lengths, tgt_lengths, token_budget, bucket_size, seed):

        self.src_lengths = np.asarray(src_lengths, dtype=np.int64)
        self.tgt_lengths = np.asarray(tgt_lengths, dtype=np.int64)

        if len(self.src_lengths) != len(self.tgt_lengths):
            raise ValueError("Length mismatch")

        if token_budget <= 0 or bucket_size <= 0:
            raise ValueError("Invalid configuration")

        if np.any(self.src_lengths + self.tgt_lengths + 2 > token_budget):
            raise ValueError("Sample exceeds budget")

        self.token_budget = token_budget
        self.bucket_size = bucket_size
        self.seed = seed

        self.lengths = np.maximum(self.src_lengths, self.tgt_lengths) + 1

        self.epoch = 0
        self._cached_batches = None

    def set_epoch(self, epoch):
        if self.epoch != epoch:
            self.epoch = epoch
            self._cached_batches = None

    def _build_batches(self, epoch):

        rng = np.random.default_rng([self.seed, epoch])
        indices = rng.permutation(len(self.src_lengths))

        batches = []

        for start in range(0, len(indices), self.bucket_size):

            chunk = indices[start:start + self.bucket_size]

            # stable sort: samples with equal length keep the same order across numpy versions
            sorted_chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]

            current_batch = []
            max_src = 0
            max_tgt = 0

            for idx in sorted_chunk:

                src_i = int(self.src_lengths[idx])
                tgt_i = int(self.tgt_lengths[idx])

                new_max_src = max(max_src, src_i)
                new_max_tgt = max(max_tgt, tgt_i)
                new_bs = len(current_batch) + 1

                cost = new_bs * (new_max_src + new_max_tgt + 2)

                if current_batch and cost > self.token_budget:
                    batches.append(current_batch)
                    current_batch = [int(idx)]
                    max_src = src_i
                    max_tgt = tgt_i
                else:
                    current_batch.append(int(idx))
                    max_src = new_max_src
                    max_tgt = new_max_tgt

            if current_batch:
                batches.append(current_batch)

        for batch in batches:
            rng.shuffle(batch)

        rng.shuffle(batches)
        return batches

    def _get_batches(self):
        if self._cached_batches is None:
            self._cached_batches = self._build_batches(self.epoch)
        return self._cached_batches

    def __iter__(self):
        yield from self._get_batches()

    def __len__(self):
        return len(self._get_batches())