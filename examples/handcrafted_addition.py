"""Hand-crafted weights for RoPETransformerModel performing multi-digit addition.

Zero training — every parameter is set analytically on an unmodified
``trainite.models.rope_transformer.RoPETransformerModel``.

Format (LSB-first / reversed digits):
    prompt: "<BOS>" + reversed(a) + "+" + reversed(b) + "="
    target: reversed(a + b) + "<EOS>"

Example:
    999 + 1 = 1000  ->  prompt "999+1="  ->  generates "0001" (<EOS>)

Layer responsibilities:
    Layer 1: Uniform causal attention flags whether "+" and "=" have appeared
             (SAW_PLUS, SAW_EQ), partitioning the sequence into A, B, and C.
    Layer 2: Segment-masked uniform attention computes local index fractions
             u = 1/(i+2) for a_i, b_i, c_{i-1} and u_prev = 1/(i+1) for c_{i-1};
             FFN computes u^2 via GELU(eps*u) + GELU(-eps*u).
    Layer 3: Four attention heads match index fractions (with fallback to
             <BOS>/+ returning 0 when out of bounds) to fetch a_i, b_i, a_{i-1},
             b_{i-1}; FFN computes carry_i from (a_{i-1}, b_{i-1}, c_{i-1}).
    Layer 4: Attention is idle; FFN computes s_i = a_i + b_i + carry_i,
             maps s_i mod 10 to digit logits, and emits <EOS> when both
             operands are exhausted and carry_i == 0.
"""

import math
import random

import torch

from trainite.models.rope_transformer import RoPETransformerModel
from trainite.preprocessors.char_tokenizer import CharTokenizer

# Logical signals stored as zero-sum differential pairs (x[2s], x[2s+1]) = (+v/2, -v/2).
# Zero-sum pairs keep LayerNorm's mean identically 0; the large ANCHOR pair keeps
# its std nearly constant so every Pre-LN acts as an approximate identity.
SIGNALS = [
    "ANCHOR",
    "DIGIT",
    "IS_BOS",
    "IS_PLUS",
    "IS_EQ",
    "IS_DIGIT",
    "IS_C0",
    "S_PLUS",
    "S_EQ",
    "SAW_PLUS",
    "SAW_EQ",
    "U_A",
    "U_B",
    "U_C",
    "U_CPREV",
    "U_A_SQ",
    "U_B_SQ",
    "U_C_SQ",
    "U_CPREV_SQ",
    "A_VAL",
    "A_EX",
    "B_VAL",
    "B_EX",
    "A_PREV",
    "B_PREV",
    "CARRY",
    *(f"OUT_{d}" for d in range(10)),
    "OUT_EOS",
]
SIG = {name: i for i, name in enumerate(SIGNALS)}

NUM_HEADS = 4
HEAD_DIM = 64
D_MODEL = NUM_HEADS * HEAD_DIM
FFN_DIM = 64


def _read(mat: torch.Tensor, row: int, sig_name: str, weight: float = 1.0) -> None:
    """Add ``weight * value(sig_name)`` to linear row."""
    idx = SIG[sig_name]
    mat[row, 2 * idx] += weight
    mat[row, 2 * idx + 1] -= weight


def _write(mat: torch.Tensor, col: int, sig_name: str, weight: float = 1.0) -> None:
    """Write ``weight * activation(col)`` as a zero-sum pair into ``sig_name``."""
    idx = SIG[sig_name]
    mat[2 * idx, col] += 0.5 * weight
    mat[2 * idx + 1, col] -= 0.5 * weight


def _write_step(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    neuron: int,
    read_fn,
    bias: float,
    out_sig: str | None = None,
    out_weight: float = 1.0,
) -> int:
    """Encode step(z) = GELU(z + 0.5) - GELU(z - 0.5) in two FFN neurons."""
    n0, n1 = neuron, neuron + 1
    read_fn(w1, n0)
    read_fn(w1, n1)
    b1[n0] = bias + 0.5
    b1[n1] = bias - 0.5
    if out_sig is not None:
        _write(w2, n0, out_sig, out_weight)
        _write(w2, n1, out_sig, -out_weight)
    return n1 + 1


def _set_identity_ln(ln: torch.nn.LayerNorm, d_model: int, anchor_val: float) -> None:
    scale = anchor_val * math.sqrt(2.0 / d_model)
    ln.weight.fill_(scale)
    ln.bias.zero_()


def _zero_model(model: RoPETransformerModel) -> None:
    for p in model.parameters():
        p.zero_()


def _qkv_views(attn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = attn.qkv_projection.weight.chunk(3, dim=0)
    return (
        q.view(NUM_HEADS, HEAD_DIM, D_MODEL),
        k.view(NUM_HEADS, HEAD_DIM, D_MODEL),
        v.view(NUM_HEADS, HEAD_DIM, D_MODEL),
    )


def build_addition_model(
    dtype: torch.dtype = torch.float64,
    beta: float = 5e5,
    fallback_tau: float = 1.5e-5,
) -> tuple[RoPETransformerModel, CharTokenizer]:
    """Return an unmodified RoPETransformerModel with hand-written addition weights."""
    tokenizer = CharTokenizer(charset="0123456789+=")
    model = RoPETransformerModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=D_MODEL,
        num_layers=4,
        num_heads=NUM_HEADS,
        feedforward_dim=FFN_DIM,
        dropout=0.0,
        max_seq_len=512,
        pad_token_id=tokenizer.pad_token_id,
    ).to(dtype=dtype)
    model.eval()

    anchor_val = 5000.0 if dtype == torch.float64 else 1000.0
    const_one = 1.0 / (2.0 * anchor_val)
    eps = 1e-4 if dtype == torch.float64 else 5e-3

    sqrt_d = math.sqrt(D_MODEL)
    sqrt_hd = math.sqrt(HEAD_DIM)
    # Slowest 5 RoPE pairs (w4 fastest .. w0 slowest); we place 2uv on w2 and split
    # -v^2 across (w1, w3) and -u^2 across (w0, w4) so O(d^2) RoPE cos drift cancels identically.
    slow = [HEAD_DIM // 2 - 1 - i for i in range(5)]  # [w0, w1, w2, w3, w4]
    w0, w1_f, w2_f, w3_f, w4_f = (float(model.rotary_emb.inv_freq[idx].item()) for idx in slow)
    alpha_v = (w2_f * w2_f - w1_f * w1_f) / (w3_f * w3_f - w1_f * w1_f)
    alpha_u = (w2_f * w2_f - w0 * w0) / (w4_f * w4_f - w0 * w0)
    # Two extra slow pairs for fallback tau and segment penalty (keep all 7 non-overlapping)
    fb_idx = HEAD_DIM // 2 - 6
    seg_idx = HEAD_DIM // 2 - 7

    with torch.no_grad():
        _zero_model(model)

        # --- Embeddings (divided by sqrt(d_model) because forward() scales by it) ---
        emb = model.embedding.weight
        for tid in range(1, tokenizer.vocab_size):
            a_idx = SIG["ANCHOR"]
            emb[tid, 2 * a_idx] = anchor_val / sqrt_d
            emb[tid, 2 * a_idx + 1] = -anchor_val / sqrt_d

        def set_emb_sig(tid: int, sig_name: str, val: float) -> None:
            idx = SIG[sig_name]
            emb[tid, 2 * idx] = 0.5 * val / sqrt_d
            emb[tid, 2 * idx + 1] = -0.5 * val / sqrt_d

        set_emb_sig(tokenizer.bos_token_id, "IS_BOS", 1.0)
        set_emb_sig(tokenizer.char_to_id["+"], "IS_PLUS", 1.0)
        set_emb_sig(tokenizer.char_to_id["="], "IS_EQ", 1.0)
        for d in range(10):
            tid = tokenizer.char_to_id[str(d)]
            set_emb_sig(tid, "DIGIT", float(d))
            set_emb_sig(tid, "IS_DIGIT", 1.0)
            if d == 0:
                set_emb_sig(tid, "IS_C0", 1.0)

        for block in model.blocks:
            _set_identity_ln(block.norm1, D_MODEL, anchor_val)
            _set_identity_ln(block.norm2, D_MODEL, anchor_val)
        _set_identity_ln(model.norm, D_MODEL, anchor_val)

        # --- Layer 1: segment detection (SAW_PLUS, SAW_EQ) ---
        b0 = model.blocks[0]
        _, _, v0 = _qkv_views(b0.attention)
        o0 = b0.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        # Q = K = 0 gives exact uniform causal attention over [0..t]
        _read(v0[0], 0, "IS_PLUS", 1.0)
        _read(v0[0], 1, "IS_EQ", 1.0)
        _write(o0[:, 0, :], 0, "S_PLUS", 1.0)
        _write(o0[:, 0, :], 1, "S_EQ", 1.0)

        w1, b1 = b0.feedforward[0].weight, b0.feedforward[0].bias
        w2 = b0.feedforward[3].weight
        n = 0
        # Output 1 iff count('+' in 0..t) / (t+1) >= 1e-3 (works up to seq_len ~1000; z=-10 makes GELU leak ~0)
        n = _write_step(w1, b1, w2, n, lambda w, r: _read(w, r, "S_PLUS", 20000.0), -10.0, "SAW_PLUS")
        n = _write_step(w1, b1, w2, n, lambda w, r: _read(w, r, "S_EQ", 20000.0), -10.0, "SAW_EQ")

        # --- Layer 2: segment-local index fractions u = 1/(i+2) and u^2 ---
        b1_blk = model.blocks[1]
        q1, k1, v1 = _qkv_views(b1_blk.attention)
        o1 = b1_blk.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        mask_gain = 20.0 * sqrt_hd

        # Head 0: U_A over {<BOS>} ∪ A (1 - SAW_PLUS)
        _read(q1[0], slow[0], "ANCHOR", const_one * mask_gain)
        _read(k1[0], slow[0], "ANCHOR", const_one)
        _read(k1[0], slow[0], "SAW_PLUS", -1.0)
        _read(v1[0], 0, "IS_BOS", 1.0)
        _write(o1[:, 0, :], 0, "U_A", 1.0)

        # Head 1: U_B over {+} ∪ B (SAW_PLUS - SAW_EQ)
        _read(q1[1], slow[0], "ANCHOR", const_one * mask_gain)
        _read(k1[1], slow[0], "SAW_PLUS", 1.0)
        _read(k1[1], slow[0], "SAW_EQ", -1.0)
        _read(v1[1], 0, "IS_PLUS", 1.0)
        _write(o1[:, 1, :], 0, "U_B", 1.0)

        # Head 2: U_C over {<BOS>, =} ∪ C (IS_BOS + SAW_EQ) -> 1/(i+2) for =, c_0, c_1, ...
        _read(q1[2], slow[0], "ANCHOR", const_one * mask_gain)
        _read(k1[2], slow[0], "IS_BOS", 1.0)
        _read(k1[2], slow[0], "SAW_EQ", 1.0)
        _read(v1[2], 0, "IS_EQ", 1.0)
        _write(o1[:, 2, :], 0, "U_C", 1.0)

        # Head 3: U_CPREV over {=} ∪ C (SAW_EQ) -> 1/(i+1) for c_{i-1} (i >= 1)
        _read(q1[3], slow[0], "ANCHOR", const_one * mask_gain)
        _read(k1[3], slow[0], "SAW_EQ", 1.0)
        _read(v1[3], 0, "IS_EQ", 1.0)
        _write(o1[:, 3, :], 0, "U_CPREV", 1.0)

        # FFN 2: quadratic u^2 via GELU(eps*u) + GELU(-eps*u) ≈ sqrt(2/pi) * eps^2 * u^2
        sq_scale = math.sqrt(math.pi / 2.0) / (eps * eps)
        w1, w2 = b1_blk.feedforward[0].weight, b1_blk.feedforward[3].weight
        for j, (src, dst) in enumerate(
            [("U_A", "U_A_SQ"), ("U_B", "U_B_SQ"), ("U_C", "U_C_SQ"), ("U_CPREV", "U_CPREV_SQ")]
        ):
            n0, n1 = 2 * j, 2 * j + 1
            _read(w1, n0, src, eps)
            _read(w1, n1, src, -eps)
            _write(w2, n0, dst, sq_scale)
            _write(w2, n1, dst, sq_scale)

        # --- Layer 3: fetch a_i, b_i, a_{i-1}, b_{i-1} and compute carry_i ---
        b2_blk = model.blocks[2]
        q2, k2, v2 = _qkv_views(b2_blk.attention)
        o2 = b2_blk.attention.out.weight.view(D_MODEL, NUM_HEADS, HEAD_DIM)
        beta_q = beta * sqrt_hd
        seg_pen = 2.0 * beta_q

        def wire_match_head(
            h: int,
            q_u: str,
            q_u_sq: str,
            k_v: str,
            k_v_sq: str,
            is_seg_a: bool,
            val_out: str,
            ex_out: str | None = None,
        ) -> None:
            # Score = beta * (2uv - v^2 - u^2) on real digits (with O(d^2) RoPE drift cancelled),
            # -beta*tau on fallback (<BOS>/+), and <= -beta elsewhere.
            _read(q2[h], slow[2], q_u, 2.0 * beta_q)
            _read(q2[h], slow[1], "ANCHOR", -const_one * (1.0 - alpha_v) * beta_q)
            _read(q2[h], slow[3], "ANCHOR", -const_one * alpha_v * beta_q)
            _read(q2[h], slow[0], q_u_sq, -(1.0 - alpha_u) * beta_q)
            _read(q2[h], slow[4], q_u_sq, -alpha_u * beta_q)
            _read(q2[h], fb_idx, "ANCHOR", const_one * beta_q)
            _read(q2[h], seg_idx, "ANCHOR", -const_one * seg_pen)

            _read(k2[h], slow[2], k_v, 1.0)
            _read(k2[h], slow[1], k_v_sq, 1.0)
            _read(k2[h], slow[3], k_v_sq, 1.0)
            _read(k2[h], slow[0], "ANCHOR", const_one)
            _read(k2[h], slow[4], "ANCHOR", const_one)
            if is_seg_a:
                # Real A digits: 1 - SAW_PLUS - IS_BOS; fallback: IS_BOS (zero its U=1 key); non-A: SAW_PLUS
                _read(k2[h], slow[2], "IS_BOS", -1.0)
                for s_i in (slow[1], slow[3], slow[0], slow[4]):
                    _read(k2[h], s_i, "IS_BOS", -1.0)
                for s_i in (slow[0], slow[4]):
                    _read(k2[h], s_i, "SAW_PLUS", -1.0)
                _read(k2[h], fb_idx, "IS_BOS", -fallback_tau)
                _read(k2[h], seg_idx, "SAW_PLUS", 1.0)
                _read(v2[h], 0, "DIGIT", 1.0)
                if ex_out is not None:
                    _read(v2[h], 1, "ANCHOR", const_one)
                    _read(v2[h], 1, "IS_BOS", -1.0)
            else:
                # Real B digits: SAW_PLUS - SAW_EQ - IS_PLUS; fallback: IS_PLUS (zero its U=1 key); non-B: 1 - SAW_PLUS + SAW_EQ
                _read(k2[h], slow[2], "IS_PLUS", -1.0)
                for s_i in (slow[1], slow[3]):
                    _read(k2[h], s_i, "IS_PLUS", -1.0)
                for s_i in (slow[0], slow[4]):
                    _read(k2[h], s_i, "ANCHOR", -const_one)
                    _read(k2[h], s_i, "SAW_PLUS", 1.0)
                    _read(k2[h], s_i, "SAW_EQ", -1.0)
                    _read(k2[h], s_i, "IS_PLUS", -1.0)
                _read(k2[h], fb_idx, "IS_PLUS", -fallback_tau)
                _read(k2[h], seg_idx, "ANCHOR", const_one)
                _read(k2[h], seg_idx, "SAW_PLUS", -1.0)
                _read(k2[h], seg_idx, "SAW_EQ", 1.0)
                _read(v2[h], 0, "DIGIT", 1.0)
                if ex_out is not None:
                    _read(v2[h], 1, "ANCHOR", const_one)
                    _read(v2[h], 1, "IS_PLUS", -1.0)

            _write(o2[:, h, :], 0, val_out, 1.0)
            if ex_out is not None:
                _write(o2[:, h, :], 1, ex_out, 1.0)

        wire_match_head(0, "U_C", "U_C_SQ", "U_A", "U_A_SQ", True, "A_VAL", "A_EX")
        wire_match_head(1, "U_C", "U_C_SQ", "U_B", "U_B_SQ", False, "B_VAL", "B_EX")
        wire_match_head(2, "U_CPREV", "U_CPREV_SQ", "U_A", "U_A_SQ", True, "A_PREV")
        wire_match_head(3, "U_CPREV", "U_CPREV_SQ", "U_B", "U_B_SQ", False, "B_PREV")

        # FFN 3: carry_i = 0 if IS_EQ else 1[a_{i-1} + b_{i-1} + 0.5 * 1[c_{i-1}==0] >= 9.25]
        w1, b1 = b2_blk.feedforward[0].weight, b2_blk.feedforward[0].bias
        w2 = b2_blk.feedforward[3].weight

        def read_carry_arg(w: torch.Tensor, r: int) -> None:
            _read(w, r, "A_PREV", 20.0)
            _read(w, r, "B_PREV", 20.0)
            _read(w, r, "IS_C0", 10.0)
            _read(w, r, "IS_EQ", -400.0)

        _write_step(w1, b1, w2, 0, read_carry_arg, -20.0 * 9.25, "CARRY")

        # --- Layer 4: s_i = a_i + b_i + carry_i -> mod 10 logits and <EOS> ---
        b3_blk = model.blocks[3]
        w1, b1 = b3_blk.feedforward[0].weight, b3_blk.feedforward[0].bias
        w2 = b3_blk.feedforward[3].weight
        n = 0

        # STOP = 1 iff ¬A_EX ∧ ¬B_EX ∧ CARRY == 0
        def read_stop(w: torch.Tensor, r: int) -> None:
            _read(w, r, "A_EX", -10.0)
            _read(w, r, "B_EX", -10.0)
            _read(w, r, "CARRY", -10.0)

        n = _write_step(w1, b1, w2, n, read_stop, 5.0, "OUT_EOS", 2.0)

        # Shared step boundaries B_k = 1[s_i >= k - 0.5] for k = 0..20
        def read_sum(w: torch.Tensor, r: int) -> None:
            _read(w, r, "A_VAL", 10.0)
            _read(w, r, "B_VAL", 10.0)
            _read(w, r, "CARRY", 10.0)

        for k in range(21):
            n0, n1 = n, n + 1
            read_sum(w1, n0)
            read_sum(w1, n1)
            bias = -10.0 * (k - 0.5)
            b1[n0] = bias + 0.5
            b1[n1] = bias - 0.5
            # B_k contributes +1 to OUT_{k mod 10} (for k <= 19) and -1 to OUT_{(k-1) mod 10} (for k >= 1)
            if k <= 19:
                _write(w2, n0, f"OUT_{k % 10}", 1.0)
                _write(w2, n1, f"OUT_{k % 10}", -1.0)
            if k >= 1:
                _write(w2, n0, f"OUT_{(k - 1) % 10}", -1.0)
                _write(w2, n1, f"OUT_{(k - 1) % 10}", 1.0)
            n += 2

        # --- Final output projection ---
        proj_w, proj_b = model.proj.weight, model.proj.bias
        proj_b.fill_(-10.0)
        for d in range(10):
            tid = tokenizer.char_to_id[str(d)]
            _read(proj_w, tid, f"OUT_{d}", 1.0)
            proj_b[tid] = 0.0
        _read(proj_w, tokenizer.eos_token_id, "OUT_EOS", 1.0)
        proj_b[tokenizer.eos_token_id] = 0.0

    return model, tokenizer


@torch.no_grad()
def predict_sum(model: RoPETransformerModel, tokenizer: CharTokenizer, a: int, b: int) -> int:
    prompt = f"{a}"[::-1] + "+" + f"{b}"[::-1] + "="
    ids = [tokenizer.bos_token_id] + tokenizer.encode(prompt)
    max_new = max(len(str(a)), len(str(b))) + 2
    out_chars: list[str] = []
    for _ in range(max_new):
        logits = model(torch.tensor([ids], dtype=torch.long))
        next_id = int(logits[0, -1].argmax().item())
        if next_id == tokenizer.eos_token_id:
            break
        out_chars.append(tokenizer.id_to_char[next_id])
        ids.append(next_id)
    if not out_chars:
        raise ValueError(f"Model emitted immediate EOS for {a} + {b}")
    return int("".join(out_chars)[::-1])


def verify() -> None:
    edge_cases = [
        (0, 0),
        (0, 1),
        (1, 0),
        (5, 5),
        (9, 9),
        (9, 1),
        (99, 1),
        (1, 99),
        (999, 1),
        (99999, 1),
        (123, 456),
        (99999, 99999),
        (5, 12345),
        (10000000000, 99999999999),
        (123456789012345, 987654321098765),
        (10**35 - 1, 1),
        (10**35 - 1, 10**35 - 1),
        (7, 10**34 - 3),
    ]
    rng = random.Random(42)

    for dtype, beta, tau, digit_counts in [
        (torch.float32, 3e5, 2e-5, [1, 2, 3, 5, 7, 8]),
        (torch.float64, 5e7, 5e-7, [1, 2, 3, 5, 10, 20, 30, 35]),
    ]:
        model, tokenizer = build_addition_model(dtype=dtype, beta=beta, fallback_tau=tau)
        max_nd = max(digit_counts)
        total = 0
        for a, b in edge_cases:
            if max(len(str(a)), len(str(b))) > max_nd:
                continue
            got = predict_sum(model, tokenizer, a, b)
            assert got == a + b, f"[{dtype}] {a} + {b}: got {got}, expected {a + b}"
            total += 1
        for nd in digit_counts:
            lo = 0 if nd == 1 else 10 ** (nd - 1)
            hi = 10**nd - 1
            for _ in range(10):
                a = rng.randint(lo, hi)
                b = rng.randint(0, hi)
                got = predict_sum(model, tokenizer, a, b)
                assert got == a + b, f"[{dtype}] {nd}-digit {a} + {b}: got {got}, expected {a + b}"
                total += 1
        print(f"{dtype}: PASS ({total}/{total} tests, up to {max_nd} digits)")


if __name__ == "__main__":
    verify()
