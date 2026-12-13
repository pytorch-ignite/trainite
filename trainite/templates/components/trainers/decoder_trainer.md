# Trainer

`Trainer` (registered as `decoder-trainer`) is the default training loop for this project.

It is built on PyTorch-Ignite and already handles the things you usually want on day one:

- training and evaluation loops
- optimizer setup
- mixed precision (AMP: float32, fp16, bf16) via Hugging Face Accelerate
- multi-GPU distributed data parallel (DDP) support via Hugging Face Accelerate
- learning-rate warmup + decay
- checkpoints
- early stopping
- TensorBoard logging

## What it expects

`Trainer` works with a model that returns logits shaped like:

```python
(batch, seq_len, vocab_size)
```

and a batch that looks like:

```python
{
    "input_ids": Tensor,
    "labels": Tensor,
    "attention_mask": Tensor,  # Optional
}
```

It uses cross-entropy loss and ignores label value `-100`.

## What happens during training

For each batch:

1. move batch to device
2. run forward pass
3. compute cross-entropy loss
4. backpropagate
5. clip gradients if `grad_clip_norm` is set
6. step optimizer

At the end of each epoch it also runs evaluation on:

- training data
- validation data, if present

At the end of the training run, it runs a final evaluation on the test data, if present.

## Logging and checkpoints

`Trainer` saves a run directory like this:

```text
outputs/<run_name>/<timestamp>/
```

Inside it you get:

- `config.yaml`
- `output.log`
- `last_*` checkpoint
- `best_*` checkpoint if validation exists
- TensorBoard logs

## Config knobs

### `epochs`
How many full passes over the training data to run.

### `precision`
Mixed precision training mode: `"float32"` (default), `"fp16"`, or `"bf16"`.
Managed automatically via Hugging Face Accelerate.

- `"float32"`: Standard full precision.
- `"fp16"`: Half precision with dynamic loss scaling (recommended for NVIDIA GPUs with Tensor Cores).
- `"bf16"`: Bfloat16 mixed precision without loss scaling (recommended for Ampere+ GPUs or modern CPUs/TPUs).

### `log_every_steps`
How often to print training updates.

### `grad_clip_norm`
If set, gradients are clipped before the optimizer step.

This can help when training becomes unstable.

### `early_stopping_patience`
Number of epochs to wait for validation loss improvement before stopping training early. Set to `null` to disable early stopping.

### `inference_every_epochs`
Run qualitative generation/inference tests on the model every N epochs. Set to `null` to disable.

### `inference_num_samples`
Number of random prompt samples to generate and log during the evaluation inference phase.

### `max_inference_new_tokens`
Maximum number of new tokens to generate per sample.

### `collate_fn`
Batch construction config (`trainite init` populates `_target_: trainer.CausalLMCollateFn`). When setting `collate_fn` in `config.yaml`, `_target_` is required (or set `collate_fn: null` to use the DataLoader default). Options passed to `CausalLMCollateFn`:

- `pack`: when `true`, packs multiple training sequences into shared rows using First-Fit Decreasing bin-packing and emits `position_ids` (resetting at each sequence boundary) plus a `doc_mask` isolating attention per packed sequence. Validation, test, and training-set metric evaluation stay left-padded.
- `max_seq_len`: maximum packed sequence length per row when `pack` is `true` (optional; defaults to the longest item in each batch). Raises an error if a training item exceeds this length.

## Distributed Training (Multi-GPU)

`Trainer` uses [Hugging Face Accelerate](https://huggingface.co/docs/accelerate/index) to scale seamlessly across multiple GPUs without code changes.

Launch distributed training using `accelerate launch`:

```bash
# Launch directly specifying the number of processes:
accelerate launch --num_processes=4 main.py config.yaml

# Or configure your environment interactively once:
accelerate config
# And launch with saved settings:
accelerate launch main.py config.yaml
```

Accelerate automatically handles DDP wrapping, data partitioning (distributed samplers), and metric synchronization across all processes. Checkpoints and evaluation logs are automatically isolated to the main process (rank 0).

For further reading, see:
- [Launching Distributed Code](https://huggingface.co/docs/accelerate/basic_tutorials/launch)
- [Accelerate Command Line Reference](https://huggingface.co/docs/accelerate/package_reference/cli)

## What to tweak first

If you are just getting started, the usual first changes are:

- `epochs`
- `precision`
- `log_every_steps`
- `grad_clip_norm`
- `early_stopping_patience`
- optimizer settings in `config.yaml`

## If you want to customize behavior

Edit `trainer.py` if you want to:

- change how loss is computed
- add gradient accumulation
- add new metrics
- change checkpoint rules
- change validation frequency
- change logging behavior

The main places to look are:

- `_train_step`
- `_eval_step`
- `_attach_metrics`

## Minimal config example

```yaml
trainer:
  epochs: 10
  precision: bf16  # float32, fp16, or bf16
  log_every_steps: 20
  grad_clip_norm: 1.0
  inference_every_epochs: null
  inference_num_samples: 5
  max_inference_new_tokens: 16
  inference_temperature: null
  collate_fn:
    _target_: trainer.CausalLMCollateFn
```

## Good starting rule

If the run fails or looks unstable, check these first:

- input and label shapes match
- `vocab_size` is large enough for the dataset
- `max_seq_len` is long enough
- learning rate is not too high
