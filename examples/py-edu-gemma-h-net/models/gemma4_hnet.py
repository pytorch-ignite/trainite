from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from models.gemma4_dense import build_gemma4_layers, doc_mask_from_positions


class _Mamba2Layer(nn.Module):
    """Adapter exposing transformers' Mamba2Block with Gemma4DenseBlock's forward signature."""

    def __init__(self, hidden_size: int, stage_cfg: dict[str, Any], layer_idx: int) -> None:
        super().__init__()
        from transformers.models.mamba2.configuration_mamba2 import Mamba2Config
        from transformers.models.mamba2.modeling_mamba2 import Mamba2Block

        expand = stage_cfg.get("mamba_expand", 2)
        head_dim = stage_cfg.get("head_dim", 64)
        inner_dim = expand * hidden_size
        if inner_dim % head_dim != 0:
            raise ValueError(f"Mamba2 expand * hidden_size ({inner_dim}) must be divisible by head_dim ({head_dim})")
        cfg = Mamba2Config(
            hidden_size=hidden_size,
            state_size=stage_cfg.get("mamba_state_size", 64),
            num_heads=inner_dim // head_dim,
            head_dim=head_dim,
            expand=expand,
            n_groups=stage_cfg.get("mamba_n_groups", 1),
            conv_kernel=stage_cfg.get("mamba_conv_kernel", 4),
            chunk_size=stage_cfg.get("mamba_chunk_size", 64),
            use_conv_bias=False,
            residual_in_fp32=False,
        )
        self.block = Mamba2Block(cfg, layer_idx=layer_idx)
        # Mamba2Block constructs Mamba2Mixer with initialize_mixer_weights=False, leaving A_log/D/dt_bias uninitialized.
        self.block.mixer.init_mamba2_weights()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        doc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if doc_mask is not None:
            raise ValueError("Mamba2 stages do not isolate packed documents; set trainer.pack=false")
        return self.block(hidden_states, attention_mask=attention_mask).to(hidden_states.dtype)


def _build_stage_blocks(
    stage_cfg: dict[str, Any],
    hidden_size: int,
    num_layers: int,
    default_heads: int,
    default_kv_heads: int,
    gemma_kwargs: dict[str, Any],
) -> nn.ModuleList:
    block_type = stage_cfg.get("block_type", "gemma4")
    if block_type == "mamba2":
        return nn.ModuleList(_Mamba2Layer(hidden_size, stage_cfg, layer_idx=i) for i in range(num_layers))
    if block_type != "gemma4":
        raise ValueError(f"Unknown stage block_type: {block_type!r}")
    n_heads = stage_cfg.get("num_attention_heads", default_heads)
    n_kv_heads = stage_cfg.get("num_key_value_heads", default_kv_heads)
    _, blocks = build_gemma4_layers(
        hidden_size,
        num_layers,
        n_heads,
        n_kv_heads,
        stage_cfg.get("dense_intermediate_size", 768),
        head_dim=stage_cfg.get("head_dim", hidden_size // n_heads),
        layer_pattern=stage_cfg.get("layer_pattern", "s"),
        sliding_window=stage_cfg.get("sliding_window", 128),
        **gemma_kwargs,
    )
    return blocks


class RoutingModule(nn.Module):
    """Causal cosine-similarity boundary predictor (H-Net Eq. 2 & 3, arXiv:2507.07955)."""

    def __init__(self, hidden_size: int, target_compression: float = 4.0) -> None:
        super().__init__()
        if target_compression <= 1.0:
            raise ValueError("target_compression must be greater than 1.0")
        self.target_compression = float(target_compression)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = attention_mask.bool()
        q = F.normalize(self.q_proj(hidden_states).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(hidden_states).float(), dim=-1, eps=1e-6)

        probs = q.new_ones(hidden_states.shape[:2])
        if hidden_states.shape[1] > 1:
            cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
            probs[:, 1:] = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)

        # Anchor p=1 on each sequence's first non-pad token and at packed document boundaries.
        new_doc = doc_ids != F.pad(doc_ids[:, :-1], (1, 0), value=-1)
        anchor = mask & (~F.pad(mask[:, :-1], (1, 0), value=False) | new_doc)
        probs = torch.where(anchor, torch.ones_like(probs), probs)
        probs = torch.where(mask, probs, torch.zeros_like(probs))

        boundaries = (probs >= 0.5) & mask
        confidence = torch.where(boundaries, probs, 1.0 - probs)

        real_count = mask.sum().clamp(min=1)
        boundary_rate = boundaries.float().sum() / real_count
        mean_prob = probs.sum() / real_count
        n = self.target_compression
        ratio_loss = (n / (n - 1.0)) * (
            (n - 1.0) * boundary_rate * mean_prob + (1.0 - boundary_rate) * (1.0 - mean_prob)
        )
        return probs, boundaries, confidence, torch.stack([ratio_loss, boundary_rate.detach(), mean_prob.detach()])


def _chunk(
    hidden_states: torch.Tensor,
    probs: torch.Tensor,
    boundaries: torch.Tensor,
    doc_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, _, hidden_size = hidden_states.shape
    # shortcut: .item() syncs device; replace with fixed chunk capacity if torch.compile / graph capture is needed.
    max_chunks = max(1, int(boundaries.sum(dim=-1).max().item()))
    chunk_ids = boundaries.to(torch.long).cumsum(dim=-1) - 1
    batch_idx, seq_idx = boundaries.nonzero(as_tuple=True)
    chunk_idx = chunk_ids[batch_idx, seq_idx]

    chunks = hidden_states.new_zeros(batch_size, max_chunks, hidden_size)
    chunks[batch_idx, chunk_idx] = hidden_states[batch_idx, seq_idx]
    chunk_probs = probs.new_zeros(batch_size, max_chunks)
    chunk_probs[batch_idx, chunk_idx] = probs[batch_idx, seq_idx]
    chunk_mask = boundaries.new_zeros(batch_size, max_chunks)
    chunk_mask[batch_idx, chunk_idx] = True
    chunk_doc_ids = doc_ids.new_zeros(batch_size, max_chunks)
    chunk_doc_ids[batch_idx, chunk_idx] = doc_ids[batch_idx, seq_idx]
    return chunks, chunk_probs, chunk_mask, chunk_doc_ids, chunk_ids.clamp(min=0)


def _dechunk(
    chunk_states: torch.Tensor,
    chunk_probs: torch.Tensor,
    chunk_mask: torch.Tensor,
    plug_back_idx: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    # Parallel O(log M) scan in fp32 for z_t = p_t * v_t + (1 - p_t) * z_{t-1}.
    a = torch.where(chunk_mask, 1.0 - chunk_probs, torch.ones_like(chunk_probs))
    b = torch.where(chunk_mask.unsqueeze(-1), chunk_probs.unsqueeze(-1) * chunk_states.float(), 0.0)
    stride = 1
    while stride < chunk_states.shape[1]:
        a_next = a[:, stride:] * a[:, :-stride]
        b_next = a[:, stride:].unsqueeze(-1) * b[:, :-stride] + b[:, stride:]
        a = torch.cat([a[:, :stride], a_next], dim=1)
        b = torch.cat([b[:, :stride], b_next], dim=1)
        stride *= 2

    expanded = b.gather(1, plug_back_idx.unsqueeze(-1).expand(-1, -1, chunk_states.shape[-1])).to(chunk_states.dtype)
    return torch.where(attention_mask.bool().unsqueeze(-1), expanded, torch.zeros_like(expanded))


class HNetStage(nn.Module):
    """One recursive H-Net stage: Encoder -> Dynamic Chunk -> Main/Inner -> DeChunk -> Decoder."""

    def __init__(
        self,
        hidden_size: int,
        inner_hidden_size: int,
        encoder_blocks: nn.ModuleList,
        decoder_blocks: nn.ModuleList,
        main_network: nn.Module,
        target_compression: float = 4.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder_blocks
        self.decoder = decoder_blocks
        self.main_network = main_network
        self.routing = RoutingModule(hidden_size, target_compression=target_compression)
        self.proj_in = (
            nn.Identity() if hidden_size == inner_hidden_size else nn.Linear(hidden_size, inner_hidden_size, bias=False)
        )
        self.proj_out = (
            nn.Identity() if hidden_size == inner_hidden_size else nn.Linear(inner_hidden_size, hidden_size, bias=False)
        )
        # Zero-init forces early training signal through the chunked main network before skip routing grows.
        self.residual_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.residual_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        doc_ids, doc_mask = doc_mask_from_positions(position_ids, attention_mask)
        x = hidden_states
        for layer in self.encoder:
            x = layer(x, position_ids, attention_mask, doc_mask=doc_mask)

        probs, boundaries, confidence, routing_stat = self.routing(x, attention_mask, doc_ids)
        chunks, chunk_probs, chunk_mask, chunk_doc_ids, plug_back_idx = _chunk(x, probs, boundaries, doc_ids)
        main_in = self.proj_in(chunks)

        if doc_mask is None:
            chunk_pos_ids = (chunk_mask.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0)
            chunk_doc_mask = None
        else:
            global_idx = torch.arange(chunk_mask.shape[1], device=chunk_mask.device).expand(chunk_mask.shape[0], -1)
            chunk_new_doc = chunk_mask & (chunk_doc_ids != F.pad(chunk_doc_ids[:, :-1], (1, 0), value=-1))
            doc_offset = torch.where(chunk_new_doc, global_idx, 0).cummax(dim=-1).values
            chunk_pos_ids = torch.where(chunk_mask, global_idx - doc_offset, 0)
            chunk_doc_mask = chunk_doc_ids[:, :, None] == chunk_doc_ids[:, None, :]

        if isinstance(self.main_network, HNetStage):
            main_out, inner_stats = self.main_network(main_in, chunk_mask, chunk_pos_ids)
        else:
            main_out = main_in
            for layer in self.main_network:
                main_out = layer(main_out, chunk_pos_ids, chunk_mask, doc_mask=chunk_doc_mask)
            inner_stats = []

        dechunked = _dechunk(self.proj_out(main_out), chunk_probs, chunk_mask, plug_back_idx, attention_mask)
        # STE confidence=1.0 in forward, gradient=dc_t in backward to reinforce helpful boundary choices.
        ste_confidence = (1.0 + (confidence - confidence.detach())).to(x.dtype).unsqueeze(-1)
        out = dechunked * ste_confidence + self.residual_proj(x)
        for layer in self.decoder:
            out = layer(out, position_ids, attention_mask, doc_mask=doc_mask)
        return out, [routing_stat, *inner_stats]


class Gemma4HNetModel(nn.Module):
    """Tokenizer-free H-Net language model built from Gemma 4 Dense blocks."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 256,
        *,
        stages: list[dict[str, Any]] | None = None,
        main_hidden_size: int | None = None,
        main_num_layers: int = 6,
        main_num_attention_heads: int = 4,
        main_num_key_value_heads: int = 2,
        main_dense_intermediate_size: int = 1536,
        main_head_dim: int | None = 64,
        main_layer_types: tuple[str, ...] | None = None,
        main_layer_pattern: str | None = "ssg",
        main_sliding_window: int | None = 512,
        rope_theta: float = 10_000.0,
        rope_scaling_factor: float = 1.0,
        rotary_fraction: float = 1.0,
        attention_dropout: float = 0.0,
        pad_token_id: int | None = None,
        global_num_key_value_heads: int | None = None,
        global_head_dim: int | None = None,
        global_rope_theta: float | None = 1_000_000.0,
        global_rope_scaling_factor: float | None = None,
        global_rotary_fraction: float | None = 0.25,
        global_key_equals_value: bool = True,
    ) -> None:
        super().__init__()
        gemma_kwargs = {
            "rope_theta": rope_theta,
            "rope_scaling_factor": rope_scaling_factor,
            "rotary_fraction": rotary_fraction,
            "attention_dropout": attention_dropout,
            "global_num_key_value_heads": global_num_key_value_heads,
            "global_head_dim": global_head_dim,
            "global_rope_theta": global_rope_theta,
            "global_rope_scaling_factor": global_rope_scaling_factor,
            "global_rotary_fraction": global_rotary_fraction,
            "global_key_equals_value": global_key_equals_value,
        }
        if not stages:
            stages = [{"hidden_size": hidden_size}]
        if stages[0].get("hidden_size", hidden_size) != hidden_size:
            raise ValueError("stages[0].hidden_size must match top-level hidden_size")

        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        if pad_token_id is not None:
            self.token_embedding.weight.data[pad_token_id].zero_()
        self.embedding_scale = hidden_size**0.5
        self.num_stages = len(stages)

        inner_dim = main_hidden_size or hidden_size
        _, inner_network = build_gemma4_layers(
            inner_dim,
            main_num_layers,
            main_num_attention_heads,
            main_num_key_value_heads,
            main_dense_intermediate_size,
            head_dim=main_head_dim,
            layer_types=main_layer_types,
            layer_pattern=main_layer_pattern,
            sliding_window=main_sliding_window,
            **gemma_kwargs,
        )

        # Build stages inside-out so stage 0 wraps stage 1, which wraps the main Gemma 4 trunk.
        next_dim = inner_dim
        network: nn.Module = inner_network
        for stage_cfg in reversed(stages):
            stage_dim = stage_cfg.get("hidden_size", hidden_size)
            enc_blocks = _build_stage_blocks(
                stage_cfg,
                stage_dim,
                stage_cfg.get("encoder_layers", 2),
                main_num_attention_heads,
                main_num_key_value_heads,
                gemma_kwargs,
            )
            dec_blocks = _build_stage_blocks(
                stage_cfg,
                stage_dim,
                stage_cfg.get("decoder_layers", 2),
                main_num_attention_heads,
                main_num_key_value_heads,
                gemma_kwargs,
            )
            network = HNetStage(
                hidden_size=stage_dim,
                inner_hidden_size=next_dim,
                encoder_blocks=enc_blocks,
                decoder_blocks=dec_blocks,
                main_network=network,
                target_compression=stage_cfg.get("target_compression", 4.0),
            )
            next_dim = stage_dim

        self.hnet = network
        self.final_norm = nn.RMSNorm(hidden_size, eps=1e-6)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        return_routing_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if position_ids is None:
            position_ids = (mask.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0)

        hidden_states = self.token_embedding(input_ids) * self.embedding_scale
        hidden_states, routing_stats = self.hnet(hidden_states, mask, position_ids)
        logits = F.linear(self.final_norm(hidden_states), self.token_embedding.weight)
        return (logits, torch.stack(routing_stats)) if return_routing_info else logits


class Gemma4HNetCausalLMLoss(nn.Module):
    """Cross-entropy plus H-Net dynamic chunking ratio loss."""

    requires_hnet_info = True

    def __init__(self, ratio_loss_coef: float = 0.03, ignore_index: int = -100) -> None:
        super().__init__()
        self.ratio_loss_coef = ratio_loss_coef
        self.ignore_index = ignore_index
        self.cross_entropy = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, outputs: tuple[torch.Tensor, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        logits, routing_stats = outputs
        lm_loss = self.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        return lm_loss + self.ratio_loss_coef * routing_stats[:, 0].mean()
