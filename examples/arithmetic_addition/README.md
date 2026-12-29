# Training a RoPE Transformer on Arithmetic Addition

This example trains a RoPE Transformer with the decoder trainer on
character-level addition problems. It has two configs that differ only
in digit order: `configs/rope_reversed.yaml` (LSB-first, i.e. reversed)
and `configs/rope_msd.yaml` (MSB-first, the standard written order):

```text
input:  321+54
target: 861
```

```text
input:  123+45
target: 168
```

It is a small, fast task for checking whether a model can learn exact
digit-by-digit addition; it also serves as a first check on longer
operands than it was trained on.

The base project was generated with `trainite==0.2.0`:

```bash
trainite init examples/arithmetic_addition --model rope-transformer --dataset arithmetic-addition --trainer decoder-trainer --run-name rope_lsd
```

The generated code is unmodified, except that the default config path
in `main.py` was changed from `config.yaml` to
`configs/rope_reversed.yaml`; hyperparameters are set only in the
configs.

## Task and data

`ArithmeticAdditionDataset` generates two-operand addition problems as
raw strings. The data format — LSB-first digits and loss on the answer
only — follows the Abacus paper (McLeish et al., 2024,
[arXiv:2405.17399](https://arxiv.org/abs/2405.17399)), cited here only
as the source of that format.

With `reverse_digits: true`, operands and answers are written
least-significant digit first, so corresponding digit columns line up:

```text
<BOS> 321+54 <SEP> 861 <EOS>
```

Only completion (answer) tokens contribute to the training loss; prompt
positions, including the trailing separator, are masked out.

Important data settings in `configs/rope_reversed.yaml`:

```yaml
preprocessor:
  _target_: preprocessors.char_tokenizer.CharTokenizer
  charset: "0123456789+"

data:
  dataset:
    size: 1000000
    min_digits: 2
    max_digits: 6
    seed: 42
    reverse_digits: true
    pad_to_width: false
    allow_duplicates: false
  val_ratio: 0.1
```

The total dataset pool contains 1,000,000 addition problems with
operands of 2 to 6 digits. Training and validation are drawn from
this pool with a 10% validation split, resulting in approximately
900,000 training samples and 100,000 validation samples, which never
overlap. The standalone test split is a separate out-of-distribution
(OOD) pool with longer operands, in the same LSB-first format:

```yaml
data:
  test:
    dataset:
      size: 1000
      min_digits: 7
      max_digits: 10
      seed: 200
      reverse_digits: true
      pad_to_width: false
      allow_duplicates: false
```

## Model and training

The model is the generated decoder-only RoPE Transformer
(`models/rope_transformer.py`) trained with the generated decoder
trainer (`trainer.py`):

```yaml
model:
  _target_: models.rope_transformer.RoPETransformerModel
  hidden_size: 128
  num_layers: 4
  num_heads: 4
  feedforward_dim: 256
  dropout: 0.0
  max_seq_len: 128

optimizer:
  _target_: torch.optim.AdamW
  lr: 0.001

trainer:
  epochs: 30
  precision: bf16
  grad_clip_norm: 1.0
  log_every_steps: 50
  early_stopping_patience: null
  inference_every_epochs: 10
  max_inference_new_tokens: 16
  collate_fn:
    pack: true
    max_seq_len: 128
```

Training batches are packed (first-fit decreasing, up to `max_seq_len`
tokens), with position ids reset per sequence and a document mask so
packed sequences do not attend to each other, while validation, test
and train-eval loaders stay unpacked. `max_seq_len` must be set to a
number; with `null`, packing has no effect. Packing was only
smoke-tested on CPU (float32, 1 epoch) for both digit orders, with no
GPU or bf16 results and no speed claims.

`hidden_size` must be divisible by `num_heads`, and the resulting head
dimension must be even.

## Metrics

Training reports teacher-forced metrics on the answer tokens:

- `loss`: cross-entropy over answer tokens.
- `token_accuracy`: accuracy across individual answer tokens.

Every 10 epochs the trainer also logs qualitative generation samples,
and after training it evaluates on the OOD test split if present. The
test split reports teacher-forced loss and token accuracy only, not
exact-match accuracy over whole answers.

## Run the example

From this directory, pass the config path explicitly, choosing one of
the two configs:

```bash
uv sync
uv run python main.py configs/rope_reversed.yaml
uv run python main.py configs/rope_msd.yaml
```

Training outputs are written below `outputs/rope_lsd/<timestamp>/` or
`outputs/rope_msd/<timestamp>/`, depending on the config.
Each run contains its resolved configuration, log, TensorBoard data,
and model checkpoints.

View TensorBoard metrics with:

```bash
uv run tensorboard --logdir outputs
```

## Results

Results will be added in a follow-up PR once the final experiments
have been run. No results are claimed here yet.

## Files

- `configs/rope_reversed.yaml` — LSB-first experiment configuration.
- `configs/rope_msd.yaml` — MSB-first experiment configuration.
- `main.py` — single-run entry point.
- `trainer.py` — training, metrics, generation, and checkpoints.
- `models/rope_transformer.py` — decoder-only RoPE Transformer.
- `dataset_impl/arithmetic_addition.py` — arithmetic addition dataset and prompt/completion transform.
- `dataset_impl/transformed.py` — generated dataset wrapper.
- `preprocessors/char_tokenizer.py` — configurable character tokenizer.
- `config.py`, `utils.py` — config schema and wiring.
