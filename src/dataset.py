"""Dataset, subset loader and collate function for the MT training pipeline."""
import numpy as np
import torch
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

PAD, UNK, BOS, EOS = 0, 1, 2, 3

P = Path(__file__).resolve().parents[1]


# ---- Cell 33 ----
class TranslationDataset(Dataset):
    def __init__(self,data,indices):
        self.data=data
        self.indices=indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        row=self.data[int(self.indices[index])]
        src=torch.tensor(row['src_ids'],dtype=torch.long)
        tgt=torch.tensor(row['trgt_ids'],dtype=torch.long)
        return src,tgt


# ---- Cells 32, 36, 41 packaged as one function ----
def load_subset(subset="v2s", max_len=192):
    """Returns (dataset, src_lengths, tgt_lengths). The length arrays are aligned
    with dataset positions, exactly like src_lengths_v2s / tgt_lengths_v2s in the notebook."""
    assert subset in ("v2s", "v2n")
    train_new = load_from_disk(
        str(P / "artifacts" / "BanglaNMT_tokenized_train_no_short_heldout")
    )
    z = np.load(P / "artifacts" / f"subsets_maxlen{max_len}.npz")
    indices = z[f"{subset}_indices"]
    dataset = TranslationDataset(train_new.select_columns(["src_ids", "trgt_ids"]), indices)
    return dataset, z["src_len"][indices], z["tgt_len"][indices]


# ---- Cell 74 (collate), adapted to tensors ----
def collate_fn(batch):
    # batch: [(src, tgt), ...] — 1-D long tensors, raw token ids without BOS/EOS
    bos = torch.tensor([BOS])
    eos = torch.tensor([EOS])

    src = [torch.cat([s, eos]) for s, t in batch]
    tgt_in = [torch.cat([bos, t]) for s, t in batch]
    tgt_out = [torch.cat([t, eos]) for s, t in batch]

    src = pad_sequence(src, batch_first=True, padding_value=PAD)
    tgt_in = pad_sequence(tgt_in, batch_first=True, padding_value=PAD)
    tgt_out = pad_sequence(tgt_out, batch_first=True, padding_value=PAD)

    return src, tgt_in, tgt_out