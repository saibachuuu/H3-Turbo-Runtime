"""Sol-Attn (arXiv 2607.24027) override on the optimized_attention hook.

The override runs after every existing fast-path kernel: the fused Ada FFN
(ffn_ada), the fused Q/K norm + partial-rope writeback (qk_rope_writeback) and
the chunked qkv projection all stay exactly as they are. Only the attention
core itself is replaced, and only on the sigma steps the caller listed.

The packed prefix before the target video segment (text, conditioning rows,
references and the target audio) stays exact for every query, and the
target-audio rows run dense as queries, so the generated audio never sees a
sparse pattern and fast_audio_guard keeps watching the same arithmetic.

Anything unexpected (wrong shape, dtype, missing layout or sigmas) raises
instead of silently falling back to dense, per the runtime's own policy.
"""
from contextlib import contextmanager

import torch

HEADS = 56
HEAD_DIM = 128
BLOCK = 64
SIGMA_TOLERANCE = 1e-9


def validate_token_aug(value):
    """0 or a multiple of 64 up to 256; the kernel's own rule."""
    if value % 64 or not 0 <= value <= 256:
        raise ValueError(f"token_aug must be 0 or a multiple of 64 up to 256, got {value}")
    return int(value)


def sink_spans(layout):
    """(sink_blocks, sink_q) for an H3 PackedLayout, target video last.

    sink_blocks: [0, ceil(video_start / 64)) -- the whole prefix (text,
    conditioning, references and the target audio) is attended exactly by
    every query.
    sink_q: [audio_start // 64, ceil(video_start / 64)) -- the target-audio
    rows as queries attend everything exactly.
    """
    video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        raise RuntimeError("sol override: the packed layout has no video segment")
    blocks = [0, (video[0] + BLOCK - 1) // BLOCK]
    audio = next(((a, b) for a, b, kind in layout.segments if kind == "audio"), None)
    if audio is None:
        return blocks, list(blocks)
    return blocks, [audio[0] // BLOCK, blocks[1]]


def step_is_sparse(sigma, sparse_sigmas):
    return any(abs(sigma - value) <= SIGMA_TOLERANCE for value in sparse_sigmas)


def install(model, tau, sparse_sigmas, token_aug, counters):
    """Put the sol override on the model's optimized_attention hook.

    sparse_sigmas lists the video sigmas of exactly the steps that run
    sparse; every other observed sigma runs the stock int8 attention.
    """
    import comfy_kitchen as kitchen
    from comfy.ldm.modules.attention import AttentionTensorContainer, attention_comfy_kitchen_int8

    if not kitchen.sol_attn_is_available(torch.device("cuda")):
        raise RuntimeError("no compiled sol_attn kernel for this GPU; refusing implicit dense")
    wanted = tuple(float(value) for value in sparse_sigmas)
    if not wanted:
        raise ValueError("sparse_sigmas is empty; nothing would run sparse")
    token_aug = validate_token_aug(token_aug)

    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        options = kwargs.get("transformer_options") or {}

        def dense():
            counters["sol_dense_calls"] = counters.get("sol_dense_calls", 0) + 1
            wrapped = tuple(AttentionTensorContainer(tensor) for tensor in (q, k, v))
            return attention_comfy_kitchen_int8.container_function(
                *wrapped, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        # The H3 attention calls with containers, skip_reshape=True and no
        # mask; q/k/v arrive unpacked as (1, 56, tokens, 128) float32.
        if (mask is not None or not skip_reshape or heads != HEADS
                or q.shape[-1] != HEAD_DIM or q.dtype != torch.float32):
            raise RuntimeError(f"sol override: unexpected attention call {tuple(q.shape)}, dtype {q.dtype}; "
                               "refusing implicit dense")
        layout = options.get("minimax_h3_layout")
        if layout is None or layout.seq_len != q.shape[2]:
            raise RuntimeError("sol override: no matching H3 layout; refusing implicit dense")
        sigmas = options.get("sigmas")
        if sigmas is None or len(sigmas) == 0:
            raise RuntimeError("sol override: sampler sigmas missing from transformer options")
        if not step_is_sparse(float(sigmas[0]), wanted):
            return dense()
        sink_blocks, sink_q = sink_spans(layout)
        qs, ks, vs = (tensor.transpose(1, 2).to(torch.bfloat16).contiguous() for tensor in (q, k, v))
        out = kitchen.sol_attn(qs, ks, vs, tau=tau, scale=kwargs.get("scale"),
                               sink_blocks=sink_blocks, sink_q=sink_q, token_aug=token_aug).to(q.dtype)
        counters["sol_sparse_calls"] = counters.get("sol_sparse_calls", 0) + 1
        if skip_output_reshape:
            return out.transpose(1, 2)
        return out.reshape(q.shape[0], -1, heads * HEAD_DIM)

    options = model.model_options["transformer_options"]
    previous = options.get("optimized_attention_override")
    options["optimized_attention_override"] = override
    try:
        yield {"tau": float(tau), "sparse_sigmas": wanted, "token_aug": token_aug}
    finally:
        if previous is None:
            options.pop("optimized_attention_override", None)
        else:
            options["optimized_attention_override"] = previous
