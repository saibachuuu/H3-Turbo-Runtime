"""Sol-Attn (arXiv 2607.24027) override on the optimized_attention hook.

The override runs after every existing fast-path kernel: the fused Ada FFN
(ffn_ada), the fused Q/K norm + partial-rope writeback (qk_rope_writeback) and
the chunked qkv projection all stay exactly as they are. Only the attention
core itself is replaced, and only on the sigma steps the caller listed.

The packed prefix before the target video segment (text, conditioning rows,
references and the target audio) stays exact for every query, and the
target-audio rows run dense as queries. Their inputs can still change when
earlier attention updates video rows sparsely.

Anything unexpected (wrong shape, dtype, missing layout or sigmas) raises
instead of silently falling back to dense, per the runtime's own policy.
"""
from contextlib import contextmanager

import os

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
    sink_q: the same span -- prefix rows also run dense as queries; only the
    target video rows (the bulk of the compute) run sparse.
    """
    video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        raise RuntimeError("sol override: the packed layout has no video segment")
    blocks = [0, (video[0] + BLOCK - 1) // BLOCK]
    # Prefix rows also run dense as queries: text rows are the conditioning
    # carrier, and routing their queries sparsely perturbs the whole packed
    # sequence badly enough to diverge the block chain. Only the target
    # video rows (the bulk of the compute) run sparse.
    return blocks, list(blocks)


def step_is_sparse(sigma, sparse_sigmas):
    return any(abs(sigma - value) <= SIGMA_TOLERANCE for value in sparse_sigmas)


def _finite(tensor):
    # One reduction, without materializing a full tensor of boolean flags.
    minimum, maximum = torch.aminmax(tensor)
    return (minimum > -torch.inf) & (maximum < torch.inf)


@contextmanager
def install(model, tau, sparse_sigmas, token_aug, counters, topk_ratio=0.0, sparse_blocks=None,
            *, backend="compiled"):
    """Put the sol override on the model's optimized_attention hook.

    sparse_sigmas lists the video sigmas of exactly the steps that run
    sparse; every other observed sigma runs the stock int8 attention.
    topk_ratio > 0 selects the SLA-style fixed keep-fraction instead of the
    tau threshold (tau is ignored then).
    """
    from comfy.ldm.modules.attention import AttentionTensorContainer, attention_comfy_kitchen_int8

    if backend == "compiled":
        import comfy_kitchen as kitchen

        if not kitchen.sol_attn_is_available(torch.device("cuda")):
            raise RuntimeError("no compiled sol_attn kernel for this GPU; refusing implicit dense")
        core = kitchen.sol_attn
    elif backend == "native":
        from sol_native import SolAttention

        if not sparse_blocks:
            raise ValueError("Native Sol requires an explicit --sol-blocks whitelist")
        if (torch.version.cuda is None or not torch.cuda.is_available()
                or torch.cuda.get_device_capability() < (8, 0)):
            raise RuntimeError("Native Sol requires CUDA with SM 8.0 or newer")
        core = SolAttention(tau, topk_ratio, token_aug)
    else:
        raise ValueError(f"Unknown Sol backend: {backend}")
    wanted = tuple(float(value) for value in sparse_sigmas)
    if not wanted:
        raise ValueError("sparse_sigmas is empty; nothing would run sparse")
    token_aug = validate_token_aug(token_aug)
    topk_ratio = float(topk_ratio)
    if topk_ratio and not 0.0 < topk_ratio < 1.0:
        raise ValueError(f"topk_ratio must be 0 or in (0, 1), got {topk_ratio}")

    last_block = -1
    last_sigmas = None
    sigma = None
    sparse_step = False
    pending = []
    audit = os.environ.get("H3_SOL_AUDIT") == "1"

    def check_step():
        if pending:
            flags = torch.stack([flag for _, _, flag in pending]).tolist()
            for (block, name, _), value in zip(pending, flags, strict=True):
                if name is None:
                    if not value:
                        continue
                    name = "/".join(label for bit, label in enumerate(("q", "k", "v", "output")) if value & (1 << bit))
                elif value:
                    continue
                raise RuntimeError(f"sol attention: non-finite {name} at sigma {sigma:.4f}, block {block}")
            pending.clear()

    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        nonlocal last_block, last_sigmas, sigma, sparse_step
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
        block = options.get("block_index")
        if not isinstance(block, int) or block < 0:
            raise RuntimeError("sol override: H3 block index missing from transformer options")
        sigmas = options.get("sigmas")
        if sigmas is None or len(sigmas) == 0:
            raise RuntimeError("sol override: sampler sigmas missing from transformer options")
        # H3 visits blocks in order within one forward, sharing the sigma
        # tensor. Read the new sigma and the previous step's flags only here.
        if block <= last_block or sigmas is not last_sigmas:
            check_step()
            last_sigmas = sigmas
            sigma = float(sigmas[0])
            sparse_step = step_is_sparse(sigma, wanted)
        last_block = block
        if not sparse_step or (sparse_blocks is not None and block not in sparse_blocks):
            return dense()
        sink_blocks, sink_q = sink_spans(layout)
        if backend == "native":
            out, bad = core(q, k, v, sink_blocks[1], kwargs.get("scale"))
            pending.append((block, None, bad))
        else:
            qs, ks, vs = (tensor.transpose(1, 2).to(torch.bfloat16).contiguous() for tensor in (q, k, v))
            out = core(qs, ks, vs, tau=tau, scale=kwargs.get("scale"), sink_blocks=sink_blocks,
                       sink_q=sink_q, token_aug=token_aug, topk_ratio=topk_ratio).to(q.dtype)
            pending.extend((block, name, _finite(tensor))
                           for name, tensor in (("q", qs), ("k", ks), ("v", vs), ("output", out)))
        counters["sol_sparse_calls"] = counters.get("sol_sparse_calls", 0) + 1
        result = out.transpose(1, 2) if skip_output_reshape else out.reshape(q.shape[0], -1, heads * HEAD_DIM)
        if audit and "sol_audit_maxdiff" not in counters:
            wrapped = tuple(AttentionTensorContainer(tensor) for tensor in (q, k, v))
            reference = attention_comfy_kitchen_int8.container_function(
                *wrapped, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            counters["sol_audit_maxdiff"] = float((result - reference).abs().max())
            dump = os.environ.get("H3_SOL_AUDIT_DUMP", "")
            if dump:
                from safetensors.torch import save_file
                if backend == "native":
                    qs, ks, vs = (t.transpose(1, 2).to(torch.bfloat16).contiguous() for t in (q, k, v))
                save_file({"q": qs, "k": ks, "v": vs}, dump)
            print("H3_SOL_AUDIT dumped", dump, "maxdiff", counters["sol_audit_maxdiff"], flush=True)
        return result

    options = model.model_options["transformer_options"]
    previous = options.get("optimized_attention_override")
    options["optimized_attention_override"] = override
    try:
        yield {"backend": backend, "tau": float(tau), "sparse_sigmas": wanted, "token_aug": token_aug,
               "topk_ratio": topk_ratio, "sparse_blocks": None if sparse_blocks is None else sorted(sparse_blocks)}
        check_step()
    finally:
        if previous is None:
            options.pop("optimized_attention_override", None)
        else:
            options["optimized_attention_override"] = previous
