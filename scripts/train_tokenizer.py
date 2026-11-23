"""
train_tokenizer.py   (notebook cells 1, 2, 3)

Run from the repo root:  python scripts/train_tokenizer.py
If the tokenizer already exists, training is skipped and only the verification runs.
"""
import sentencepiece as spm
from pathlib import Path
from datasets import load_from_disk

P = Path(__file__).resolve().parents[1]
(P / "tokenizer").mkdir(exist_ok=True)

model_file = P / "tokenizer" / "spm_bpe_32k.model"

if not model_file.exists():

    train = load_from_disk(str(P / "artifacts" / "BanglaNMT_final"))["train"]

    # One sentence per line; English and Bangla go into the same file (joint vocabulary)
    text_path = P / "tokenizer" / "train_text.txt"
    with open(text_path, "w", encoding="utf-8") as f:
        for en, bn in zip(train["en"], train["bn"]):
            f.write(en + "\n")
            f.write(bn + "\n")

    print("Lines written:", 2 * len(train))
    spm.SentencePieceTrainer.train(
        input=str(P/'tokenizer'/'train_text.txt'),
        model_prefix=str(P/'tokenizer'/'spm_bpe_32k'),
        vocab_size=32000,
        model_type='bpe',
        character_coverage=0.995,
        byte_fallback=True,
        split_digits=True,
        normalization_rule_name='identity',
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        max_sentence_length=16384,        # default (4192 bytes) would silently drop long Bangla lines
        num_threads=8,
    )
    print("Done")

sp = spm.SentencePieceProcessor(model_file=str(P / "tokenizer" / "spm_bpe_32k.model"))
print("Vocab size:", sp.get_piece_size())
print("pad/unk/bos/eos ids:", sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id())

val = load_from_disk(str(P / "artifacts" / "BanglaNMT_final"))["validation"]
en_s, bn_s = val["en"][:2000], val["bn"][:2000]


def stats(sents):
    words = sum(len(s.split()) for s in sents)
    ids = sp.encode(sents)
    tokens = sum(len(x) for x in ids)
    unk = sum(x.count(sp.unk_id()) for x in ids)
    return tokens / words, unk, tokens


for name, sents in [("EN", en_s), ("BN", bn_s)]:
    fertility, unk, tokens = stats(sents)
    print(f"{name}: fertility = {fertility:.2f} tokens/word, unk = {unk}, total tokens = {tokens}")

# Round trip: encode -> decode must give back the original text
bad = 0
for s in en_s + bn_s:
    if sp.decode(sp.encode(s)) != s:
        bad += 1
print("Round-trip mismatches:", bad, "/", len(en_s) + len(bn_s))

# Look at one example of each language
print(sp.encode(bn_s[0], out_type=str))
print(sp.encode(en_s[0], out_type=str))