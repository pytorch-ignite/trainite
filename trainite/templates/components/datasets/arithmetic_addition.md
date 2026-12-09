# Arithmetic Addition dataset

This dataset generates synthetic character-level addition problems, following the data format used by the Abacus paper (McLeish et al., 2024). It is a small, fast task for checking whether a model can learn exact digit-by-digit arithmetic and how well it generalizes to longer operands.

## What each sample looks like

Each dataset item is a dictionary of raw strings plus metadata:

```python
{
    "source": "123+45",
    "target": "168",
    "original_source": "123+45",
    "original_target": "168",
    "operand_lengths": (3, 2),
    "digit_order": "msd_first",
}
```

* `source` / `target` are the strings that get tokenized. With `reverse_digits=True` they are written least-significant digit first; with `pad_to_width=True` every operand is zero-padded to `max_digits`.
* `original_source` / `original_target` keep the conventional most-significant-digit-first strings for readable logs and reports.
* `operand_lengths` is `(digits_a, digits_b)`, useful for per-length exact-match reporting.
* `digit_order` is `"msd_first"` or `"lsd_first"`.

## Tokenizer

This dataset yields raw text strings, so it uses the character-level preprocessor (`char`). The transform masks every prompt position (including the separator) out of the loss, so only the answer digits and the end-of-sequence token contribute.

## Train/val/test splitting

The dataset itself only generates one flat, deterministic pool of unique problems. Splitting is decided by the data config:

* **train / val** are drawn from one shared pool with `random_split`, so they can never overlap.
* **test** is a separate pool by default, configured with longer operands (5 digits) and a different seed. This is the out-of-distribution (OOD) evaluation used by the example.
* Set `test: null` to skip test evaluation, or customize `test` (e.g. with the same digit range and a different seed) for an in-distribution test split.

> [!WARNING]
> Keep formatting parameters (such as `reverse_digits` and `pad_to_width`) consistent between `data.dataset` and `data.test.dataset`. If you change them for train/val, update the standalone `test` split to match so the model is evaluated in the same format it was trained on.

## Config knobs

### `size`
How many unique problems to generate in the pool.

### `min_digits` / `max_digits`
The operand digit range. For example, `2` / `4` trains on 2- to 4-digit numbers.

### `seed`
Controls dataset generation so runs are repeatable.

### `reverse_digits`
Write operands and answers least-significant digit first, which lines up digit columns for addition.

### `pad_to_width`
Zero-pad every operand to `max_digits` and pad the answer to `max_digits + 1` for the carry.

`reverse_digits` and `pad_to_width` are separate formats; pick one.

### `allow_duplicates`
Defaults to `false` (all generated problems in the pool are unique). Set to `true` to sample with replacement without rejecting duplicate problems.

## Minimal config example

```yaml
data:
  dataset:
    _target_: dataset_impl.arithmetic_addition.ArithmeticAdditionDataset
    size: 10000
    min_digits: 2
    max_digits: 4
    seed: 42
    reverse_digits: false
    pad_to_width: false
    allow_duplicates: false
  transform:
    _target_: dataset_impl.arithmetic_addition.PromptCompletionTransform
    ignore_index: -100
  val_ratio: 0.1
  test:
    dataset:
      _target_: dataset_impl.arithmetic_addition.ArithmeticAdditionDataset
      size: 1000
      min_digits: 5
      max_digits: 5
      seed: 200
    transform:
      _target_: dataset_impl.arithmetic_addition.PromptCompletionTransform
      ignore_index: -100
    dataloader:
      batch_size: 32
      shuffle: false
```

## When to change this file

Edit `dataset_impl/arithmetic_addition.py` if you want to:

* change how operands are sampled or formatted
* change the padding or digit-order rules
* change how the prompt and labels are built

## Good starting rule

Start with `min_digits: 2`, `max_digits: 4`, and a 5-digit test split. Once the model reaches high exact-match accuracy on validation, evaluate on longer operands to measure length generalization.
