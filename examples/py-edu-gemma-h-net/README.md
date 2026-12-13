# Testing H-Net Dynamic Chunking on Gemma 4 (`py-edu-gemma`)

Can tokenizer-free **H-Net dynamic chunking** ([arXiv:2507.07955](https://arxiv.org/abs/2507.07955),
Cartesia's [*From Tokens to Bytes*](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)) improve our
~13M-parameter `py-edu-gemma` Python model compared to the BPE-tokenized `Gemma4DenseModel` baseline?

This experiment holds the architecture family (`Gemma4DenseBlock`), dataset (`Avelina/python-edu-cleaned`),
parameter budget (~13.0M total parameters), training loop, and HumanEval+ mini evaluator fixed, swapping
only the 8,192-vocab BPE tokenizer for raw UTF-8 bytes (`vocab_size=258`) plus learned H-Net dynamic chunking.

## Why pure-PyTorch H-Net around Gemma 4 blocks?

* PyTorch and Hugging Face `transformers` do not include a native H-Net implementation (`cartesia-ai`'s
  Hugging Face repos store 1B+ pretrained checkpoints backed by `goombalab/hnet`, which depends on CUDA-only
  `mamba_ssm` / `flash_attn` kernels and uses Mamba-2/Llama blocks rather than Gemma 4).
* Wrapping `Gemma4DenseBlock` directly with H-Net's `RoutingModule`, dynamic chunking/dechunking, and
  `ratio_loss` keeps the A/B test strictly controlled (Gemma 4 + BPE vs. Gemma 4 + H-Net) with zero extra
  CUDA build dependencies.

## Experiment arms

| | `configs/dense.yaml` (baseline) | `configs/hnet_1stage.yaml` | `configs/hnet_1stage_mamba.yaml` | `configs/hnet_2stage.yaml` |
|---|---|---|---|
| model | `Gemma4DenseModel` | `Gemma4HNetModel` (1-stage) | `Gemma4HNetModel` (1-stage, Mamba-2 outer) | `Gemma4HNetModel` (2-stage) |
| preprocessor | `python_bpe` (vocab 8,193) | `utf8_bytes` (vocab 258) | `utf8_bytes` (vocab 258) | `utf8_bytes` (vocab 258) |
| max sequence length | 512 tokens | 2,048 UTF-8 bytes | 2,048 UTF-8 bytes | 2,048 UTF-8 bytes |
| hierarchy | 8 layers (`d=256`, `ffn=1536`) | enc 2 + main 8 (`N=4`) + dec 2 | Mamba-2 enc 2 + Gemma4 main 8 (`N=4`) + Mamba-2 dec 2 | stage0 (`d=192`, `N=4`) -> stage1 (`d=256`, `N=2`) -> main 6 |
| loss | `CausalLMCrossEntropyLoss` | `Gemma4HNetCausalLMLoss` (`ratio_loss_coef=0.03`) | `Gemma4HNetCausalLMLoss` (`ratio_loss_coef=0.03`) | `Gemma4HNetCausalLMLoss` (`ratio_loss_coef=0.03`) |
| parameters, total | 13,051,400 | ~13.14M | ~13.06M | ~13.06M |

## Comparing BPE and byte models fairly

Token-level cross-entropy (`loss`) is **not** directly comparable across tokenizers because one BPE token
averages ~3.5–4 UTF-8 bytes. `trainer.py` therefore logs **Bits-Per-Byte (`bpb`)** on every evaluator:

```text
bpb = total_completion_nll_nats / (total_utf8_completion_bytes * ln(2))
```

Both `bpb` and **HumanEval+ mini** (`humaneval_max_new_tokens: 768` bytes ≈ `192` BPE tokens) provide an
apples-to-apples comparison across all arms.

## Run the experiment

From this directory:

```bash
uv sync
uv run python main.py configs/dense.yaml
uv run python main.py configs/hnet_1stage.yaml
uv run python main.py configs/hnet_1stage_mamba.yaml
uv run python main.py configs/hnet_2stage.yaml
```
*(Optional on CUDA GPUs: installing `causal-conv1d` and `mamba-ssm` makes `transformers`' `Mamba2Block` use fused CUDA kernels automatically instead of its PyTorch fallback.)*

For local TensorBoard instead of ClearML, set `logger: tensorboard` in the config and run:

```bash
uv run tensorboard --logdir outputs
```

### Cloud (SkyPilot)

```bash
uv sync --extra sky
uv run sky launch sky.yaml --env CONFIG=configs/hnet_1stage.yaml
uv run sky launch sky.yaml --env CONFIG=configs/dense.yaml
uv run sky launch sky.yaml --env CONFIG=configs/hnet_2stage.yaml
```
