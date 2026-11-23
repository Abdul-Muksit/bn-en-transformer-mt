# bn-en-transformer-mt

Encoder-decoder Transformer for English-to-Bangla machine translation, built from scratch in PyTorch, together with a data-quality study of the BanglaNMT corpus.

**Research question:** How do quality-based filtering of BanglaNMT (length-ratio and LaBSE similarity) and the inclusion of very short pairs affect the translation quality of a from-scratch Transformer trained under a fixed budget?

## Status

| Stage | State |
|---|---|
| Data preprocessing (normalization, ratio filter, LaBSE filter) | Done |
| Joint SentencePiece BPE tokenizer (32k) | Done |
| Short-pair held-out set (1,000 pairs) | Done |
| Token-budget batch sampler and collate function | Done (unit-tested) |
| Transformer model | Next |
| Training loop and evaluation | Planned |
| Baselines and data-filtering ablation | Planned |
| Error analysis and write-up | Planned |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate

# Install PyTorch from https://pytorch.org
pip install -r requirements.txt
```

`requirements.txt` installs `csebuetnlp/normalizer` directly from GitHub, so `git` must be available.

## Repository layout

```text
scripts/      Data pipeline:
              explore.py
              norm.py
              prepare.py
              train_tokenizer.py
              tokenize_data.py
              make_short_heldout.py
              build_subsets.py
              verify_data.py
              measure_padding.py

notebooks/    Exploration and analysis behind filtering thresholds

results/      Configs, logs and generated statistics

configs/      Experiment configurations

src/          Dataset, collate function and token-budget batch sampler
              (model and training code to follow)

tokenizer/    SentencePiece model and vocabulary

tests/        Unit tests

artifacts/    Generated datasets, index arrays and cached scores (not tracked by git)
```

Large datasets and generated artifacts are stored in `artifacts/` and are not tracked by git.

## Data pipeline

To rebuild the training data from scratch, run the following commands from the repository root, in order:

```bash
python scripts/norm.py
python scripts/prepare.py
python scripts/train_tokenizer.py
python scripts/tokenize_data.py
python scripts/make_short_heldout.py
python scripts/build_subsets.py
python scripts/verify_data.py
python scripts/measure_padding.py   # optional: padding analysis only
python -m pytest
```

### Pipeline steps

| Step | Script | What it does |
|---|---|---|
| 1 | `norm.py` | Downloads `csebuetnlp/BanglaNMT` and normalizes the Bangla side with `csebuetnlp/normalizer`. English is unchanged. |
| 2 | `prepare.py` | Applies length-ratio and LaBSE filtering to long pairs, adds the `is_long` flag, and performs final text cleanup. Validation and test are cleaned without removing pairs. |
| 3 | `train_tokenizer.py` | Trains a joint SentencePiece BPE tokenizer with a 32k vocabulary. |
| 4 | `tokenize_data.py` | Tokenizes the datasets and generates token-length statistics. |
| 5 | `make_short_heldout.py` | Holds out 1,000 short training pairs for separate evaluation. |
| 6 | `build_subsets.py` | Builds the length-restricted v2-S and v2-N training subsets. |
| 7 | `verify_data.py` | Verifies the generated datasets and relevant data constraints. |
| 8 | `measure_padding.py` | Measures the padding of token-budget batching against unsorted batching (analysis only, writes nothing). |

A pair is **long** if both sides have at least 5 whitespace-separated words, counted before the final whitespace cleanup (see "Known issues that are left in the data" below).
Pairs with fewer than 5 words on either side are considered **short**. They are retained in v2-S but excluded from v2-N.

`prepare.py` asserts the expected pair count after every step, so an unexpected result stops the script instead of silently producing different data.

The LaBSE scores are cached in `artifacts/train_labse_cosines.npy`, which is not tracked by git. If the file is missing, `prepare.py` recomputes the scores, which takes hours on a GPU.

Token-length statistics are printed by `scripts/tokenize_data.py`.

## Dataset versions

### Original filtered datasets

These counts represent the datasets after the filtering stages, before creating the short-pair held-out set and applying the token-length restriction.

| Version | Description | Train pairs |
|---|---|---:|
| v1 | Length-ratio filter only | 2,351,313 |
| v2-S | v1 + LaBSE filter, short pairs kept | 2,177,739 |
| v2-N | v2-S without short pairs (`is_long == False` removed) | 1,320,869 |

Validation: 597 pairs. Test: 1,000 pairs. Neither split is filtered.

v2-S and v2-N originate from the same filtered dataset (`BanglaNMT_final`). v2-N is obtained by retaining rows where `is_long == True`.

### Training subsets

Before constructing the final training subsets, 1,000 short pairs were removed from the training table and stored separately as `BanglaNMT_short_heldout`.

The remaining training table contains 2,176,739 pairs. Applying the token-length restriction removes another 3,602 pairs.

| Version | Pairs | Definition |
|---|---:|---|
| v2-S | 2,173,137 | Filtered training pairs satisfying `max(src_len, tgt_len) + 1 <= 192` |
| v2-N | 1,317,277 | v2-S pairs with `is_long == True` |

Pairs exceeding the 192-token length restriction are excluded from training.

The held-out short set contains 1,000 short pairs sampled (seed 42) from those whose English and Bangla strings each occur only once in the training table, so no exact copy of either side remains in training. It is separate from the main validation and test splits.

## Data findings

### Bangla Unicode normalization

- Dataset: BanglaNMT (train split).
- Checked a random sample of 10,000 Bangla sentences (seed 42) before and after `csebuetnlp/normalizer`.
- 5,624 of 10,000 sentences (56%) changed.
- In every changed sentence, the first change was a nukta decomposition:
  - য় → য + ় : 4,964
  - ড় → ড + ় : 641
  - ঢ় → ঢ + ় : 19
- These variants look identical on screen but differ at the code-point level, which would otherwise split the same word into two tokens and distort BLEU/chrF++.
- Decision: normalize the Bangla side of the whole dataset, and normalize both references and model outputs at evaluation time.
- Limitation: only the first change per sentence was counted.

### Length-ratio filter

- Metric: `s = (en_len - bn_len) / max(en_len, bn_len)` over word counts.
- Long pairs with `s <= -0.4373` or `s >= 0.5710` are removed.
- The cut-offs come from the distribution of `s`; samples of the removed pairs were inspected manually.
- Short pairs are excluded from this filtering step: with 1–4 words, one extra word changes `s` by a large amount, so cut-offs derived from long pairs do not apply to them.
- After this step: 2,351,313 pairs, of which 1,494,443 are long.

### LaBSE filter

- Each long pair is scored by the cosine similarity of its English and Bangla LaBSE embeddings.
- Threshold: `0.65718675`, the 10th percentile of LaBSE cosines on a 200-pair sample of long pairs (`results/mid_labse_cosines.npy`).
- This removed 173,574 pairs (11.6% of the long pairs).
- The threshold is a heuristic. The v1 / v2-S / v2-N comparison is the actual test of whether the filtering helps.

### Short pairs

- 856,870 pairs have fewer than 5 words on at least one side (approximately 39.3% of v2-S).
- They contain useful material (about 25,000 number pairs such as `1796732 <-> ১৭৯৬৭৩২`) but also dictionary-style word pairs, some of them wrong.
- They are kept and flagged (`is_long == False`) in v2-S.
- v2-S vs v2-N measures the effect of including short pairs.
- A separate set of 1,000 short pairs is held out from training for short-pair evaluation.

### Checks that required no change

- Exact duplicate `(en, bn)` pairs in train: 0.
- Train sources do not appear in validation or test.
- Bangla side: Bengali digits in 21.42% of pairs, Latin digits in 4 pairs.
- The English side contains no Bengali digits.
- Zero-width or control characters: 0 on the Bangla side, 1 on the English side.
- URLs or HTML on the English side: about 0.09% of pairs.
- English side with less than 30% Latin letters: 1.29%. Almost all of these are numbers, citations or symbols; at most about 90 pairs contain another script.

### Known issues that are left in the data

- One English sentence can have several different Bangla translations (133,542 English sentences) and the reverse (109,939 Bangla sentences). Most are valid alternatives; some are noisy. These pairs are kept.
- Partial alignments, where one side contains extra text, and number mismatches (for example 2013 vs 2016) pass both filters.
- Sentence-final punctuation is not uniform. In long pairs, 5.71% of Bangla sentences end with `.` instead of the danda. The training data is not changed for this; evaluation normalizes the final punctuation of references and outputs (see below).
- Some pairs look like religious-publication text with scripture citations. Domain skew will be examined in the error analysis.
- The `is_long` flag uses word counts taken before the final text cleanup (the same counts used by the length-ratio and LaBSE filters). The cleanup removes the space before the Bangla danda, so a standalone danda no longer counts as a word. As a result, 1,374 pairs flagged long (about 0.10% of long pairs) have fewer than 5 words on the Bangla side in the final text. No pair changes in the other direction (short to long: 0). This was left unchanged because the effect on the v2-S / v2-N comparison is negligible.

## Experimental plan

### Tokenizer

A joint SentencePiece BPE tokenizer with a 32k vocabulary is shared across experiments, so vocabulary differences do not enter the comparison.

Configuration:

- Algorithm: BPE
- Vocabulary size: 32,000
- Byte fallback: enabled
- Digit splitting: enabled
- SentencePiece normalization: disabled
- Special token IDs:
  - PAD: 0
  - UNK: 1
  - BOS: 2
  - EOS: 3

The Bangla text is normalized during preprocessing, so no additional SentencePiece normalization is applied.

### Model

- Architecture: Pre-LN encoder-decoder Transformer.
- Implementation: PyTorch, built from scratch.
- Initial target: base-size configuration.
- Label smoothing.
- AdamW optimizer with warmup.
- Token-budget batching.
- Tied embeddings.

### Main experiment

Train on v1, v2-S and v2-N with identical architecture, hyperparameters, seeds, tokenizer and training-token budget.

The purpose is to isolate the effects of quality-based filtering and short-pair inclusion rather than differences in model configuration or training budget.

Report differences across seeds where possible.

### Evaluation

- sacreBLEU and chrF++ on the test set, with the evaluation signatures reported.
- chrF++ by reference-length bucket:
  - Under 5 words
  - 5–15 words
  - 15–30 words
  - Over 30 words
- Separate evaluation on the 1,000-pair short held-out set.
- An external set (FLORES-200 en→bn) to check generalization beyond BanglaNMT.
- Baseline: the released BanglaT5 en→bn model, evaluated with the same evaluation code.
- References and outputs are both passed through `csebuetnlp/normalizer` and final-punctuation normalization before scoring.

## Known limitations

- The tokenizer was trained before the short-pair held-out split was created. Consequently, the text of those 1,000 sentences was present in the unsupervised tokenizer training corpus. They were not used for supervised model training.
- Training pairs longer than 192 tokens under the defined length criterion are excluded from training. This removes 3,602 pairs (approximately 0.17% of the training table).
- Validation and test splits are not subject to the training length restriction.
- The LaBSE threshold is heuristic rather than a manually verified boundary between correct and incorrect translations.
- Some noisy alignments, partial translations and number mismatches remain in the dataset despite filtering.
- The `is_long` flag is based on word counts before the final text cleanup, so 1,374 long pairs (about 0.10%) have fewer than 5 Bangla words in the final text (see "Known issues that are left in the data").
- The short held-out set is drawn only from short pairs with globally unique English and Bangla strings, so frequent short phrases are under-represented. Its scores describe unique short pairs, not all short pairs.

## Results

TBD.

## Acknowledgements

- BanglaNMT dataset: https://huggingface.co/datasets/csebuetnlp/BanglaNMT
- Bangla text normalizer: https://github.com/csebuetnlp/normalizer
- LaBSE: https://huggingface.co/sentence-transformers/LaBSE
- FLORES-200: https://huggingface.co/datasets/facebook/flores

## License

See `LICENSE`.