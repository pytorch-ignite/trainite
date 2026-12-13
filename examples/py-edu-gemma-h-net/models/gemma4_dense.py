from typing import Any

# Architecture reference: https://github.com/rwightman/gemma4_pytorch_codex

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def _apply_rope_rotation(
    x1: torch.Tensor,
    x2: torch.Tensor,
    position_ids: torch.Tensor,
    theta: float,
    scaling_factor: float,
    head_dim: int,
    num_rotary_pairs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the RoPE 2D rotation to pairs drawn from the two head halves.

    For each pair `(x1[i], x2[i])`, RoPE applies the rotation matrix
    `[[cos, -sin], [sin, cos]]`. Dimensions after `num_rotary_pairs` are
    returned unchanged, which implements partial rotary embeddings.
    """
    if num_rotary_pairs == 0:
        return x1, x2

    # One frequency per rotated pair. Lower dimensions rotate faster:
    # inv_freq[i] = 1 / theta^(2i / head_dim).
    freq_exponents = (2.0 / head_dim) * torch.arange(
        num_rotary_pairs,
        device=x1.device,
        dtype=torch.float32,
    )
    inv_freq = 1.0 / (theta**freq_exponents)

    # Outer product of token positions and inverse frequencies gives one angle
    # per `[batch, sequence, rotary_pair]`. Scaling > 1 slows rotation so the
    # model can represent longer contexts.
    angles = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq
    angles = angles / scaling_factor

    # Insert the singleton head axis so these broadcast over every attention
    # head: `[batch, sequence, 1, rotary_pair]`.
    sin = torch.sin(angles).unsqueeze(-2)
    cos = torch.cos(angles).unsqueeze(-2)

    # Separate dimensions that receive RoPE from dimensions that pass through.
    x1_rotary = x1[..., :num_rotary_pairs]
    x2_rotary = x2[..., :num_rotary_pairs]
    x1_pass = x1[..., num_rotary_pairs:]
    x2_pass = x2[..., num_rotary_pairs:]

    # Standard 2D rotation: (a, b) -> (a cos - b sin, b cos + a sin).
    rotated_x1 = x1_rotary * cos - x2_rotary * sin
    rotated_x2 = x2_rotary * cos + x1_rotary * sin

    return (
        torch.cat([rotated_x1, x1_pass], dim=-1),
        torch.cat([rotated_x2, x2_pass], dim=-1),
    )


def apply_text_rope(
    x: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    theta: float,
    scaling_factor: float = 1.0,
    rotary_fraction: float | None = 1.0,
) -> torch.Tensor:
    """Apply split-half RoPE to projected query or key states.

    Unlike interleaved RoPE, Gemma pairs the first and second halves of each
    attention head: dimension `i` pairs with `i + head_dim / 2`. RoPE is
    applied before attention, independently to the query and key tensors.

    Args:
        x: Tensor shaped `[batch, sequence, heads, head_dim]`.
        position_ids: Token positions shaped `[batch, sequence]`.
        theta: RoPE base frequency (`rope_theta` in model configs).
        scaling_factor: Context-extension factor (`rope_scaling.factor` in configs).
        rotary_fraction: Fraction of `head_dim` to rotate
            (`partial_rotary_factor` or `rope_proportion` in configs).
    """
    head_dim = x.shape[-1]
    half_dim = head_dim // 2

    # Each rotation consumes one dimension from each half, so rotating a
    # fraction of `head_dim` means half as many 2D rotation pairs.
    rotary_fraction = 1.0 if rotary_fraction is None else rotary_fraction
    num_rotary_pairs = int((rotary_fraction * head_dim) // 2)
    num_rotary_pairs = max(0, min(num_rotary_pairs, half_dim))

    # Gemma's split-half layout pairs (x[i], x[i + head_dim / 2]).
    x1, x2 = x.split(half_dim, dim=-1)
    x1, x2 = _apply_rope_rotation(
        x1,
        x2,
        position_ids,
        theta,
        scaling_factor,
        head_dim,
        num_rotary_pairs,
    )
    return torch.cat([x1, x2], dim=-1).to(dtype=x.dtype)


def create_sliding_mask(
    positions: torch.Tensor,
    sliding_window: int,
    cache_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Create the bidirectional local mask used by the official JAX port.

    Positions whose distance is smaller than `sliding_window` can attend to
    each other. Causality, if required by the attention layer, is applied
    separately. The result has shape `[batch, query_length, key_length]`.
    """
    if cache_positions is None:
        cache_positions = positions

    # Expand query and key positions into pairwise `[batch, query, key]`
    # comparisons. This supports different query and KV-cache lengths.
    cache_positions = cache_positions[:, None, :]
    positions = positions[:, :, None]
    return (cache_positions > positions - sliding_window) & (cache_positions < positions + sliding_window)


class DenseMLP(nn.Module):
    """Gemma 4's gated dense feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        # Learns which expanded features should be activated.
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        # Projects the input into the expanded feature representation.
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        # Compresses the gated expanded representation back to hidden_size.
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GeGLU: gate one expanded projection with the other, then compress it.
        return self.down_proj(gelu_tanh(self.gate_proj(x)) * self.up_proj(x))


class Gemma4TextAttention(nn.Module):
    """Checkpoint-compatible Gemma 4 text self-attention without KV caching."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        *,
        head_dim: int | None = None,
        rope_theta: float = 10_000.0,
        rope_scaling_factor: float = 1.0,
        rotary_fraction: float = 1.0,
        attention_dropout: float = 0.0,
        sliding_window: int | None = None,
        key_equals_value: bool = False,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.head_dim = head_dim or hidden_size // num_attention_heads
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if sliding_window is not None and sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError("attention_dropout must be between 0 (inclusive) and 1 (exclusive)")

        # Query asks what each token should attend to: [hidden -> query heads].
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        # Keys and values use fewer heads in Gemma's grouped-query attention.
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = (
            None if key_equals_value else nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        )
        # Output mixes the attended heads back into the model hidden size.
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, hidden_size, bias=False)

        # Gemma normalizes each attention head after projection; values have no scale.
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.v_norm = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        self.rope_theta = rope_theta
        self.rope_scaling_factor = rope_scaling_factor
        self.rotary_fraction = rotary_fraction
        self.sliding_window = sliding_window
        self.attention_dropout = attention_dropout

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        doc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        if position_ids is None:
            position_ids = torch.arange(sequence_length, device=hidden_states.device).expand(batch_size, -1)

        query = self.q_proj(hidden_states).view(batch_size, sequence_length, self.num_attention_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        value = (
            key
            if self.v_proj is None
            else self.v_proj(hidden_states).view(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        )

        query = apply_text_rope(
            self.q_norm(query),
            position_ids,
            theta=self.rope_theta,
            scaling_factor=self.rope_scaling_factor,
            rotary_fraction=self.rotary_fraction,
        )
        key = apply_text_rope(
            self.k_norm(key),
            position_ids,
            theta=self.rope_theta,
            scaling_factor=self.rope_scaling_factor,
            rotary_fraction=self.rotary_fraction,
        )
        value = self.v_norm(value)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        causal_mask = torch.ones(sequence_length, sequence_length, device=hidden_states.device, dtype=torch.bool).tril()
        allowed = causal_mask.expand(batch_size, -1, -1)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                allowed = allowed & attention_mask[:, None, :].bool()
            elif attention_mask.ndim == 3:
                allowed = allowed & attention_mask.bool()
            else:
                raise ValueError("attention_mask must have 2 or 3 dimensions")
        if doc_mask is not None:
            allowed = allowed & doc_mask
        if self.sliding_window is not None:
            allowed = allowed & create_sliding_mask(position_ids, self.sliding_window)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=allowed[:, None, :, :],
            dropout_p=self.attention_dropout if self.training else 0.0,
            enable_gqa=self.num_key_value_groups > 1,
            scale=1.0,
        )

        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, -1)
        return self.o_proj(attended)


def resolve_layer_types(
    num_layers: int,
    layer_types: tuple[str, ...] | None = None,
    layer_pattern: str | None = None,
    sliding_window: int | None = None,
) -> tuple[str, ...]:
    """Resolve and validate the sequence of layer types ('sliding' or 'global').

    Args:
        num_layers: Total number of layers in the model.
        layer_types: Explicit tuple of layer types of length `num_layers`.
        layer_pattern: Compact character pattern using 's' (sliding) and 'g' (global)
            that divides `num_layers` (e.g. 'sg', 'sssssg').
        sliding_window: Context window for sliding layers. Required if any layer is 'sliding'.

    Returns:
        A tuple of layer type strings ('sliding' or 'global') of length `num_layers`.
    """
    if layer_types is not None and layer_pattern is not None:
        raise ValueError("layer_types and layer_pattern are mutually exclusive")
    if layer_pattern is not None:
        mapping = {"s": "sliding", "g": "global"}
        chars = layer_pattern.strip().lower()
        if not chars or any(c not in mapping for c in chars):
            raise ValueError("layer_pattern must only contain 's' (sliding) and 'g' (global)")
        pattern = [mapping[c] for c in chars]
        if num_layers % len(pattern) != 0:
            raise ValueError(
                f"layer_pattern {layer_pattern!r} of length {len(pattern)} does not divide num_layers={num_layers}"
            )
        layer_types = tuple(pattern * (num_layers // len(pattern)))
    if layer_types is None:
        layer_types = ("global",) * num_layers
    if len(layer_types) != num_layers:
        raise ValueError("layer_types must contain one entry per layer")
    if any(layer_type not in {"sliding", "global"} for layer_type in layer_types):
        raise ValueError("layer_types entries must be 'sliding' or 'global'")
    if "sliding" in layer_types and sliding_window is None:
        raise ValueError("sliding_window is required for sliding layers")
    return layer_types


class Gemma4DenseBlock(nn.Module):
    """Gemma 4 Dense decoder block: attention followed by dense feed-forward network."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        dense_intermediate_size: int,
        *,
        head_dim: int | None = None,
        rope_theta: float = 10_000.0,
        rope_scaling_factor: float = 1.0,
        rotary_fraction: float = 1.0,
        attention_dropout: float = 0.0,
        sliding_window: int | None = None,
        key_equals_value: bool = False,
    ) -> None:
        super().__init__()
        self.attention = Gemma4TextAttention(
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            rope_scaling_factor=rope_scaling_factor,
            rotary_fraction=rotary_fraction,
            attention_dropout=attention_dropout,
            sliding_window=sliding_window,
            key_equals_value=key_equals_value,
        )
        self.pre_attention_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.post_attention_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.pre_dense_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.dense_mlp = DenseMLP(hidden_size, dense_intermediate_size)
        self.post_dense_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.layer_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        doc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.attention(
            self.pre_attention_norm(hidden_states), position_ids, attention_mask, doc_mask=doc_mask
        )
        hidden_states = residual + self.post_attention_norm(hidden_states)

        residual = hidden_states
        dense = self.post_dense_norm(self.dense_mlp(self.pre_dense_norm(hidden_states)))
        return (residual + dense) * self.layer_scale


def doc_mask_from_positions(
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return per-position document IDs and attention isolation mask when sequences are packed."""
    diff_reset = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
    if attention_mask is not None:
        mask = attention_mask.bool()
        prev_mask = F.pad(mask[:, :-1], (1, 0), value=False)
        diff_reset = diff_reset & mask & prev_mask
    doc_ids = diff_reset.cumsum(-1)
    doc_mask = (doc_ids[:, :, None] == doc_ids[:, None, :]) if (doc_ids[:, -1] > 0).any().item() else None
    return doc_ids, doc_mask


def build_gemma4_layers(
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    dense_intermediate_size: int,
    *,
    head_dim: int | None = None,
    rope_theta: float = 10_000.0,
    rope_scaling_factor: float = 1.0,
    rotary_fraction: float = 1.0,
    attention_dropout: float = 0.0,
    layer_types: tuple[str, ...] | None = None,
    layer_pattern: str | None = None,
    sliding_window: int | None = 512,
    global_num_key_value_heads: int | None = None,
    global_head_dim: int | None = None,
    global_rope_theta: float | None = 1_000_000.0,
    global_rope_scaling_factor: float | None = None,
    global_rotary_fraction: float | None = 0.25,
    global_key_equals_value: bool = True,
) -> tuple[tuple[str, ...], nn.ModuleList]:
    """Build resolved Gemma 4 Dense blocks from a sliding/global layer spec."""
    resolved = resolve_layer_types(
        num_layers,
        layer_types=layer_types,
        layer_pattern=layer_pattern,
        sliding_window=sliding_window,
    )
    blocks = []
    for layer_type in resolved:
        is_global = layer_type == "global"
        blocks.append(
            Gemma4DenseBlock(
                hidden_size,
                num_attention_heads,
                (global_num_key_value_heads or num_key_value_heads) if is_global else num_key_value_heads,
                dense_intermediate_size,
                head_dim=(global_head_dim or head_dim) if is_global else head_dim,
                rope_theta=(global_rope_theta or rope_theta) if is_global else rope_theta,
                rope_scaling_factor=(
                    global_rope_scaling_factor
                    if is_global and global_rope_scaling_factor is not None
                    else rope_scaling_factor
                ),
                rotary_fraction=(
                    global_rotary_fraction if is_global and global_rotary_fraction is not None else rotary_fraction
                ),
                attention_dropout=attention_dropout,
                sliding_window=None if is_global else sliding_window,
                key_equals_value=is_global and global_key_equals_value,
            )
        )
    return resolved, nn.ModuleList(blocks)


class Gemma4DenseModel(nn.Module):
    """Minimal trainable Gemma 4 Dense language model."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        dense_intermediate_size: int,
        *,
        head_dim: int | None = None,
        rope_theta: float = 10_000.0,
        rope_scaling_factor: float = 1.0,
        rotary_fraction: float = 1.0,
        attention_dropout: float = 0.0,
        pad_token_id: int | None = None,
        layer_types: tuple[str, ...] | None = None,
        layer_pattern: str | None = None,
        sliding_window: int | None = 512,
        global_num_key_value_heads: int | None = None,
        global_head_dim: int | None = None,
        global_rope_theta: float | None = 1_000_000.0,
        global_rope_scaling_factor: float | None = None,
        global_rotary_fraction: float | None = 0.25,
        global_key_equals_value: bool = True,
        tie_word_embeddings: bool = True,
        final_logit_softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        # Gemma initializes embeddings with std=0.02.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        if pad_token_id is not None:
            self.token_embedding.weight.data[pad_token_id].zero_()
        self.embedding_scale = hidden_size**0.5
        self.final_logit_softcap = final_logit_softcap

        self.layer_types, self.layers = build_gemma4_layers(
            hidden_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            dense_intermediate_size,
            head_dim=head_dim,
            rope_theta=rope_theta,
            rope_scaling_factor=rope_scaling_factor,
            rotary_fraction=rotary_fraction,
            attention_dropout=attention_dropout,
            layer_types=layer_types,
            layer_pattern=layer_pattern,
            sliding_window=sliding_window,
            global_num_key_value_heads=global_num_key_value_heads,
            global_head_dim=global_head_dim,
            global_rope_theta=global_rope_theta,
            global_rope_scaling_factor=global_rope_scaling_factor,
            global_rotary_fraction=global_rotary_fraction,
            global_key_equals_value=global_key_equals_value,
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lm_head = None if tie_word_embeddings else nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        doc_mask: torch.Tensor | None = None
        if position_ids is not None:
            _, doc_mask = doc_mask_from_positions(position_ids, attention_mask)
        elif attention_mask is not None and attention_mask.ndim == 2:
            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)

        hidden_states = self.token_embedding(input_ids) * self.embedding_scale
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids, attention_mask, doc_mask=doc_mask)

        hidden_states = self.final_norm(hidden_states)
        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            logits = F.linear(hidden_states, self.token_embedding.weight)

        if self.final_logit_softcap is not None:
            logits = torch.tanh(logits / self.final_logit_softcap) * self.final_logit_softcap

        return logits


class CausalLMCollateFn:
    """Collate causal-LM items with optional First-Fit Decreasing sequence packing."""

    def __init__(
        self,
        tokenizer: Any,
        pack: bool = False,
        max_seq_len: int | None = None,
        ignore_index: int = -100,
    ) -> None:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = pad_id if pad_id is not None else 0
        self.ignore_index = ignore_index
        self.pack = pack
        self.max_seq_len = max_seq_len

    def __call__(self, batch: list[Any]) -> dict[str, torch.Tensor]:
        if not self.pack:
            result = {
                "input_ids": pad_sequence(
                    [item.train_input_ids for item in batch],
                    batch_first=True,
                    padding_value=self.pad_token_id,
                    padding_side="left",
                ),
                "attention_mask": pad_sequence(
                    [item.attention_mask for item in batch],
                    batch_first=True,
                    padding_value=0,
                    padding_side="left",
                ),
                "labels": pad_sequence(
                    [item.train_label_ids for item in batch],
                    batch_first=True,
                    padding_value=self.ignore_index,
                    padding_side="left",
                ),
            }
            if batch and hasattr(batch[0], "target"):
                result["target_bytes"] = torch.tensor(
                    [len(item.target.encode("utf-8")) for item in batch],
                    dtype=torch.long,
                )
            return result

        max_item_len = max(len(item.train_input_ids) for item in batch)
        if self.max_seq_len is not None and max_item_len > self.max_seq_len:
            raise ValueError(f"Item length {max_item_len} exceeds pack max_seq_len={self.max_seq_len}.")
        cap = self.max_seq_len if self.max_seq_len is not None else max_item_len

        bins: list[list[Any]] = []
        bin_lens: list[int] = []
        for item in sorted(batch, key=lambda x: len(x.train_input_ids), reverse=True):
            n = len(item.train_input_ids)
            for idx, used in enumerate(bin_lens):
                if used + n <= cap:
                    bins[idx].append(item)
                    bin_lens[idx] += n
                    break
            else:
                bins.append([item])
                bin_lens.append(n)

        pos_range = torch.arange(max_item_len, dtype=torch.long)
        return {
            "input_ids": pad_sequence(
                [torch.cat([x.train_input_ids for x in b]) for b in bins],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [torch.cat([x.attention_mask for x in b]) for b in bins],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [torch.cat([x.train_label_ids for x in b]) for b in bins],
                batch_first=True,
                padding_value=self.ignore_index,
            ),
            "position_ids": pad_sequence(
                [torch.cat([pos_range[: len(x.train_input_ids)] for x in b]) for b in bins],
                batch_first=True,
                padding_value=0,
            ),
        }


class CausalLMCrossEntropyLoss(nn.CrossEntropyLoss):
    """Cross-entropy for logits with vocabulary in the last dimension."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return super().forward(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
