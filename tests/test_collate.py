import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import TranslationDataset, collate_fn, PAD, BOS, EOS
from src.sampler import TokenBudgetBatchSampler

# Toy data: raw token ids, no BOS/EOS
src_ids = [[10, 20, 30], [11, 12, 13, 14], [15, 16], [17, 18, 19]]
tgt_ids = [[21, 22], [23, 24, 25], [26], [27, 28, 29]]

TOKEN_BUDGET = 20


def test_toy_pipeline():

    toy_data = [{"src_ids": s, "trgt_ids": t} for s, t in zip(src_ids, tgt_ids)]
    train_dataset = TranslationDataset(toy_data, np.arange(len(toy_data)))

    sampler = TokenBudgetBatchSampler(
        src_lengths=[len(x) for x in src_ids],
        tgt_lengths=[len(x) for x in tgt_ids],
        token_budget=TOKEN_BUDGET,
        bucket_size=4,
        seed=42,
    )

    train_loader = DataLoader(
        train_dataset, batch_sampler=sampler, collate_fn=collate_fn, num_workers=0
    )

    for epoch in range(2):

        sampler.set_epoch(epoch)

        seen = [p for batch in sampler for p in batch]
        assert sorted(seen) == list(range(len(train_dataset)))

        for src, tgt_in, tgt_out in train_loader:

            assert tgt_in.shape == tgt_out.shape

            m = tgt_in[:, 1:] != PAD
            assert torch.equal(tgt_in[:, 1:][m], tgt_out[:, :-1][m])

            assert torch.all((tgt_out == EOS).sum(dim=1) == 1)
            assert torch.all(tgt_in[:, 0] == BOS)

            cost = src.numel() + tgt_in.numel()
            assert cost <= TOKEN_BUDGET, cost


def test_values_and_padding():
    batch = [
        (torch.tensor([10, 20, 30]), torch.tensor([21, 22])),
        (torch.tensor([11, 12, 13, 14]), torch.tensor([23, 24, 25])),
    ]
    src, tgt_in, tgt_out = collate_fn(batch)
    assert src.tolist() == [[10, 20, 30, EOS, PAD], [11, 12, 13, 14, EOS]]
    assert tgt_in.tolist() == [[BOS, 21, 22, PAD], [BOS, 23, 24, 25]]
    assert tgt_out.tolist() == [[21, 22, EOS, PAD], [23, 24, 25, EOS]]