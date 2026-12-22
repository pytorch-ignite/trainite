"""Hand-crafted weights for RoPETransformerModel performing string reversal.

Zero training — every parameter is set analytically on an unmodified
``trainite.models.rope_transformer.RoPETransformerModel``.

Matches the repo's ``examples/string_reversal/`` format and tokenizer:
    charset : "@alphanumeric" (62 chars, vocab_size = 67)
    prompt  : <BOS> source <SEP>
    target  : reversed(source) <EOS>

Layer responsibilities (3 layers total):
    Layer 1: Uniform causal attention (Q = K = 0) counts <SEP>; FFN emits
             SAW_SEP (0 on <BOS> and source, 1 on <SEP> and reversed output).
    Layer 2: Segment-masked uniform attention over {<SEP>} ∪ output computes
             u_tgt = 1/(i+1) at step i (i = 0 at <SEP>, 1 at r_0, ...);
             FFN maps u_tgt to (cos(-w*(2i+1)), sin(-w*(2i+1))) via a
             telescoping sum of step functions.
    Layer 3: RoPE mirror-copy head! Q = (cos(-w*(2i+1)), sin(-w*(2i+1))) and
             K = (1, 0) yield dot product cos(w*(t - p - (2i+1))), uniquely
             maximized at p = t - (2i+1) = L - i (s_{L-1-i}, or <BOS> when
             i == L). Copies the 62-char one-hot + IS_BOS (-> <EOS>) straight
             through V. Layer 3 FFN is idle.
"""

import math

import torch

from trainite.datasets.string_reverse import PromptCompletionTransform, StringReverseDataset
from trainite.models.rope_transformer import RoPETransformerModel
from trainite.preprocessors.char_tokenizer import CharTokenizer

NUM_CHARS = 62  # "@alphanumeric"
NUM_HEADS = 3
HEAD_DIM = 64
D_MODEL = NUM_HEADS * HEAD_DIM  # 192
FFN_DIM = 128
MAX_STR_LEN = 32  # 2x examples/string_reversal/config.yaml max_seq_len=16
ANCHOR_VAL = 500.0
CONST_ONE = 1.0 / (2.0 * ANCHOR_VAL)
ROT_IDX = 10  # inv_freq[10] = 10000^(-20/64) ~= 0.05623 rad/token; 2pi/w ~= 111.7 tokens

# Paired zero-sum control signals: (2*i, 2*i+1) = (+v/2, -v/2).
CTRL = {name: i for i, name in enumerate(["ANCHOR", "IS_BOS", "IS_SEP", "S_SEP", "SAW_SEP", "U_TGT", "COS_T", "SIN_T"])}
BASE = 2 * len(CTRL)  # 16
CHAR_IN_START = BASE  # 16..77 (62 dims)
BAL_IN = CHAR_IN_START + NUM_CHARS  # 78
CHAR_OUT_START = BAL_IN + 1  # 79..140 (62 dims)
OUT_EOS = CHAR_OUT_START + NUM_CHARS  # 141
BAL_OUT = OUT_EOS + 1  # 142 (sum of CHAR_IN + BAL_IN == 0; sum of CHAR_OUT + OUT_EOS + BAL_OUT == 0)


def _read(mat: torch.Tensor, row: int, name: str, weight: float = 1.0) -> None:
    idx = CTRL[name]
    mat[row, 2 * idx] += weight
    mat[row, 2 * idx + 1] -= weight


def _write(mat: torch.Tensor, col: int, name: str, weight: float = 1.0) -> None:
    idx = CTRL[name]
    mat[2 * idx, col] += 0.5 * weight
    mat[2 * idx + 1, col] -= 0.5 * weight


def _set_identity_ln(ln: torch.nn.LayerNorm, d_model: int, anchor_val: float) -> None:
    ln.weight.fill_(anchor_val * math.sqrt(2.0 / d_model))
    ln.bias.zero_()


def _qkv_views(attn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = attn.qkv_projection.weight.chunk(3, dim=0)
    return (
        q.view(NUM_HEADS, HEAD_DIM, D_MODEL),
        k.view(NUM_HEADS, HEAD_DIM, D_MODEL),
        v.view(NUM_HEADS, HEAD_DIM, D_MODEL),
    )


def build_reversal_model(
    max_str_len: int = MAX_STR_LEN,
) -> tuple[RoPETransformerModel, CharTokenizer]:
    """Return an unmodified float32 RoPETransformerModel with hand-written reversal weights."""
    tokenizer = CharTokenizer(charset="@alphanumeric")
    model = RoPETransformerModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=D_MODEL,
        num_layers=3,
        num_heads=NUM_HEADS,
        feedforward_dim=FFN_DIM,
        dropout=0.0,
        max_seq_len=128,
        pad_token_id=tokenizer.pad_token_id,
    )
    model.eval()

    sqrt_d = math.sqrt(D_MODEL)
    sqrt_hd = math.sqrt(HEAD_DIM)
    slow_idx = HEAD_DIM // 2 - 1
    omega = float(model.rotary_emb.inv_freq[ROT_IDX].item())
    if omega * (2 * max_str_len + 1) >= 2 * math.pi - omega:
        raise ValueError(f"max_str_len={max_str_len} wraps around RoPE frequency {omega:.5f}")

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # --- Embeddings (divided by sqrt(d_model) because forward() scales by it) ---
        emb = model.embedding.weight
        a_idx = CTRL["ANCHOR"]
        for tid in range(1, tokenizer.vocab_size):
            emb[tid, 2 * a_idx] = ANCHOR_VAL / sqrt_d
            emb[tid, 2 * a_idx + 1] = -ANCHOR_VAL / sqrt_d

        def set_emb_ctrl(tid: int, name: str, val: float) -> None:
            idx = CTRL[name]
            emb[tid, 2 * idx] = 0.5 * val / sqrt_d
            emb[tid, 2 * idx + 1] = -0.5 * val / sqrt_d

        set_emb_ctrl(tokenizer.bos_token_id, "IS_BOS", 1.0)
        set_emb_ctrl(tokenizer.sep_token_id, "IS_SEP", 1.0)
        for c_i, ch in enumerate(tokenizer.chars):
            tid = tokenizer.char_to_id[ch]
            emb[tid, CHAR_IN_START + c_i] = 1.0 / sqrt_d
            emb[tid, BAL_IN] = -1.0 / sqrt_d

        for block in model.blocks:
            _set_identity_ln(block.norm1, D_MODEL, ANCHOR_VAL)
            _set_identity_ln(block.norm2, D_MODEL, ANCHOR_VAL)
        _set_identity_ln(model.norm, D_MODEL, ANCHOR_VAL)

        # --- Layer 1: detect whether <SEP> has appeared (SAW_SEP) ---
        b0 = model.blocks[0]
        _, _, v0 = _qkv_views(b0.attention)
        o0 = b0.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        _read(v0[0], 0, "IS_SEP", 1.0)
        _write(o0[:, 0, :], 0, "S_SEP", 1.0)

        w1, b1 = b0.feedforward[0].weight, b0.feedforward[0].bias
        w2 = b0.feedforward[3].weight
        # step(z) = GELU(z + 0.5) - GELU(z - 0.5); z=-10 when S_SEP=0, z>=+10 when S_SEP >= 1/200
        _read(w1, 0, "S_SEP", 4000.0)
        _read(w1, 1, "S_SEP", 4000.0)
        b1[0] = -10.0 + 0.5
        b1[1] = -10.0 - 0.5
        _write(w2, 0, "SAW_SEP", 1.0)
        _write(w2, 1, "SAW_SEP", -1.0)

        # --- Layer 2: compute u_tgt = 1/(i+1) over {<SEP>} ∪ output, map to RoPE target angle ---
        b1_blk = model.blocks[1]
        q1, k1, v1 = _qkv_views(b1_blk.attention)
        o1 = b1_blk.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        mask_gain = 20.0 * sqrt_hd

        _read(q1[0], slow_idx, "ANCHOR", CONST_ONE * mask_gain)
        _read(k1[0], slow_idx, "SAW_SEP", 1.0)
        _read(v1[0], 0, "IS_SEP", 1.0)
        _write(o1[:, 0, :], 0, "U_TGT", 1.0)

        # Telescoping sum over C_k = 1[u_tgt <= mid_k] (= 1 iff i >= k + 1)
        w1, b1 = b1_blk.feedforward[0].weight, b1_blk.feedforward[0].bias
        w2, b2 = b1_blk.feedforward[3].weight, b1_blk.feedforward[3].bias
        c_idx = CTRL["COS_T"]
        s_idx = CTRL["SIN_T"]
        theta0 = -omega * 1.0
        b2[2 * c_idx] = 0.5 * math.cos(theta0)
        b2[2 * c_idx + 1] = -0.5 * math.cos(theta0)
        b2[2 * s_idx] = 0.5 * math.sin(theta0)
        b2[2 * s_idx + 1] = -0.5 * math.sin(theta0)

        for k in range(max_str_len):
            u_hi = 1.0 / (k + 1)
            u_lo = 1.0 / (k + 2)
            mid = 0.5 * (u_hi + u_lo)
            slope = 16.0 / (u_hi - u_lo)  # z = +/-8 at adjacent steps -> GELU step error < 1e-10
            n0, n1 = 2 * k, 2 * k + 1
            _read(w1, n0, "U_TGT", -slope)
            _read(w1, n1, "U_TGT", -slope)
            b1[n0] = slope * mid + 0.5
            b1[n1] = slope * mid - 0.5

            t_cur = -omega * (2 * k + 1)
            t_nxt = -omega * (2 * (k + 1) + 1)
            d_cos = math.cos(t_nxt) - math.cos(t_cur)
            d_sin = math.sin(t_nxt) - math.sin(t_cur)
            _write(w2, n0, "COS_T", d_cos)
            _write(w2, n1, "COS_T", -d_cos)
            _write(w2, n0, "SIN_T", d_sin)
            _write(w2, n1, "SIN_T", -d_sin)

        # --- Layer 3: RoPE mirror copy (t - p == 2i + 1) ---
        b2_blk = model.blocks[2]
        q2, k2, v2 = _qkv_views(b2_blk.attention)
        o2 = b2_blk.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        beta_q = 16000.0 * sqrt_hd
        p0, p1 = ROT_IDX, ROT_IDX + HEAD_DIM // 2

        _read(q2[0], p0, "COS_T", beta_q)
        _read(q2[0], p1, "SIN_T", beta_q)
        _read(k2[0], p0, "ANCHOR", CONST_ONE)

        for c_i in range(NUM_CHARS):
            v2[0, c_i, CHAR_IN_START + c_i] = 1.0
            o2[CHAR_OUT_START + c_i, 0, c_i] = 1.0
            o2[BAL_OUT, 0, c_i] = -1.0
        _read(v2[0], NUM_CHARS, "IS_BOS", 1.0)
        o2[OUT_EOS, 0, NUM_CHARS] = 1.0
        o2[BAL_OUT, 0, NUM_CHARS] = -1.0

        # --- Final output projection ---
        proj_w, proj_b = model.proj.weight, model.proj.bias
        proj_b.fill_(-10.0)
        for c_i, ch in enumerate(tokenizer.chars):
            tid = tokenizer.char_to_id[ch]
            proj_w[tid, CHAR_OUT_START + c_i] = 1.0
            proj_b[tid] = 0.0
        proj_w[tokenizer.eos_token_id, OUT_EOS] = 1.0
        proj_b[tokenizer.eos_token_id] = 0.0

    return model, tokenizer


@torch.no_grad()
def predict_reverse(
    model: RoPETransformerModel,
    tokenizer: CharTokenizer,
    transform: PromptCompletionTransform,
    text: str,
) -> str:
    ids = transform.build_prompt({"source": text})
    out_chars: list[str] = []
    for _ in range(len(text) + 2):
        logits = model(torch.tensor([ids], dtype=torch.long))
        next_id = int(logits[0, -1].argmax().item())
        if next_id == tokenizer.eos_token_id:
            break
        out_chars.append(tokenizer.id_to_char[next_id])
        ids.append(next_id)
    return "".join(out_chars)


def verify() -> None:
    model, tokenizer = build_reversal_model()
    # Reload weights into a brand-new unmodified instance to prove zero external state.
    fresh = RoPETransformerModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=D_MODEL,
        num_layers=3,
        num_heads=NUM_HEADS,
        feedforward_dim=FFN_DIM,
        dropout=0.0,
        max_seq_len=128,
        pad_token_id=tokenizer.pad_token_id,
    )
    fresh.load_state_dict(model.state_dict())
    fresh.eval()
    transform = PromptCompletionTransform(tokenizer)

    edge_cases = [
        "a",
        "ab",
        "abc123",
        "aaaa",
        "abba",
        "aaaabaaa",
        "00011000",
        tokenizer.chars[:32],
        tokenizer.chars[30:],
        "AbCdEf0123456789ZzYyXx9876543210",
    ]
    total = 0
    for s in edge_cases:
        got = predict_reverse(fresh, tokenizer, transform, s)
        assert got == s[::-1], f"edge {s!r}: got {got!r}, expected {s[::-1]!r}"
        total += 1

    ds = StringReverseDataset(per_seq_size=5, min_seq_len=1, max_seq_len=MAX_STR_LEN, charset="@alphanumeric", seed=42)
    for sample in ds:
        src, tgt = sample["source"], sample["target"]
        got = predict_reverse(fresh, tokenizer, transform, src)
        assert got == tgt, f"len={len(src)} {src!r}: got {got!r}, expected {tgt!r}"
        total += 1

    print(f"torch.float32: PASS ({total}/{total} tests, lengths 1..{MAX_STR_LEN}, @alphanumeric)")


if __name__ == "__main__":
    verify()
