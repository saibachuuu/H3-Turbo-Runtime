"""H3 Sol-Attn over packed, post-RoPE FP32 Q/K/V views.

The sparsity contract follows Sol-Attn (arXiv 2607.24027): 64-token block
routing, a centroid tail, and deterministic whole-bin token promotion shared
by neighboring query blocks. The tensor-core arithmetic here is independent
of the Comfy Kitchen INT8 implementation.
"""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

BLOCK = tl.constexpr(64)
WIDTH = tl.constexpr(128)
LOG2E = math.log2(math.e)
TOKEN_SCORE_BYTES = 64 << 20


@triton.jit
def _finite_flag(x, bad, flag: tl.constexpr):
    valid = tl.sum(tl.sum((tl.abs(x) < float('inf')).to(tl.int32), 1), 0)
    if valid != x.shape[0] * x.shape[1]:
        tl.atomic_or(bad, flag, sem='relaxed')


@triton.jit
def _prepare(Q, K, V, KC, VC, QMEAN, KMEAN, VSUM, VMAX, BAD,
             T: tl.constexpr, N: tl.constexpr,
             QS: tl.constexpr, QH: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr,
             VS: tl.constexpr, VH: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = b * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, WIDTH)
    valid = t[:, None] < T
    rows = tl.minimum(T - b * BLOCK, BLOCK)
    q = tl.load(Q + t[:, None] * QS + h * QH + d[None, :], valid, 0).to(tl.bfloat16).to(tl.float32)
    _finite_flag(q, BAD, 1)
    mean = (h * N + b) * WIDTH + d
    tl.store(QMEAN + mean, tl.sum(q, 0) / rows)
    k = tl.load(K + t[:, None] * KS + h * KH + d[None, :], valid, 0).to(tl.bfloat16)
    _finite_flag(k.to(tl.float32), BAD, 2)
    packed = (h * (N * BLOCK) + t[:, None]) * WIDTH + d[None, :]
    tl.store(KC + packed, k)
    tl.store(KMEAN + mean, tl.sum(k.to(tl.float32), 0) / rows)
    v = tl.load(V + t[:, None] * VS + h * VH + d[None, :], valid, 0).to(tl.bfloat16)
    values = v.to(tl.float32)
    _finite_flag(values, BAD, 4)
    tl.store(VC + packed, v)
    tl.store(VSUM + mean, tl.sum(values, 0))
    tl.store(VMAX + mean, tl.max(tl.abs(values), 0))


@triton.jit
def _forced_or_routed(score, threshold, key, query, sink):
    return ((key < sink) | (query < sink) | (tl.abs(key - query) <= 1)
            | (score >= threshold))


@triton.jit
def _route(PROXY, THRESHOLD, IDS, COUNTS, M, L, P, CAND, REF,
           T: tl.constexpr, N: tl.constexpr, G: tl.constexpr,
           W: tl.constexpr, SINK: tl.constexpr, AUGMENT: tl.constexpr):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.arange(0, W)
    live = col < N
    row = h * N + qb
    s = tl.load(PROXY + row * N + col, live, -float('inf'))
    keep = live & _forced_or_routed(s, tl.load(THRESHOLD + row), col, qb, SINK)
    slot = tl.cumsum(keep.to(tl.int32)) - 1
    tl.store(IDS + row * N + slot, col, keep)
    tl.store(COUNTS + row, tl.sum(keep.to(tl.int32), 0))

    remaining = live & ~keep
    if AUGMENT:
        peer = qb ^ 1
        prow = h * N + tl.minimum(peer, N - 1)
        ps = tl.load(PROXY + prow * N + col, live, -float('inf'))
        peer_keeps = (peer < N) & _forced_or_routed(ps, tl.load(THRESHOLD + prow), col, peer, SINK)
        candidates = remaining & ~peer_keeps
        remaining &= peer_keeps
        if qb % 2 == 0:
            group = h * G + qb // 2
            tl.store(CAND + group * N + col, candidates, live)
            best = tl.maximum(s, ps)
            tl.store(REF + group, tl.max(tl.where(candidates, best, -float('inf')), 0))

    mp = tl.max(tl.where(remaining, s, -float('inf')), 0)
    weights = tl.where(remaining, tl.exp2(s - tl.where(mp == -float('inf'), 0., mp)), 0.)
    length = tl.minimum(T - col * BLOCK, BLOCK)
    tl.store(P + row * N + col, weights, live)
    tl.store(M + row, mp)
    tl.store(L + row, tl.sum(weights * length, 0))


@triton.jit
def _promote(SCORES, SHIFT, CAND, REF, IDS, COUNTS, M, L,
             T: tl.constexpr, N: tl.constexpr, G: tl.constexpr,
             W: tl.constexpr, AUG: tl.constexpr, SCALE: tl.constexpr, HEAD_OFFSET):
    g = tl.program_id(0)
    h = tl.program_id(1)
    local = h * G + g
    row = (h + HEAD_OFFSET) * G + g
    i = tl.arange(0, W)
    live = i < T
    eligible = tl.load(CAND + row * N + i // BLOCK, live, 0)
    logit = tl.load(SCORES + local * T + i, live, 0).to(tl.float32) * SCALE - tl.load(SHIFT + local)

    # Relative log2 bins: quarter steps about the best pooled score, then
    # coarser upper bins. Admit entire bins so ties never depend on CTA order.
    delta = logit - tl.load(REF + row)
    ranked = eligible & (delta >= -8.)
    rel = tl.minimum(tl.where(ranked, delta + 8., 0.), 86.)
    bin_id = tl.where(rel < 24., rel * 4., 96. + (rel - 24.) * 0.5).to(tl.int32)
    hist = tl.histogram(bin_id, 128, mask=ranked)
    j = tl.arange(0, 128)
    cap = tl.min(tl.where(tl.cumsum(hist, reverse=True) <= AUG, j, 128), 0)
    exact = ranked & (bin_id >= cap)
    slot = tl.cumsum(exact.to(tl.int32)) - 1
    tl.store(IDS + row * AUG + slot, i, exact)
    tl.store(COUNTS + row, tl.sum(exact.to(tl.int32), 0))

    tail = eligible & ~exact
    m = tl.max(tl.where(tail, logit, -float('inf')), 0)
    p = tl.where(tail, tl.exp2(logit - tl.where(m == -float('inf'), 0., m)), 0.)
    # The score matrix is dead after selection. Use it as the PV operand.
    tl.store(SCORES + local * T + i, p, live)
    tl.store(M + row, m)
    tl.store(L + row, tl.sum(p, 0))


@triton.jit
def _quantize_rows(value):
    scale = tl.maximum(tl.max(tl.abs(value), 1) * (1. / 127.), 1e-8)
    return libdevice.rint(value / scale[:, None]).to(tl.int8), scale


@triton.jit
def _pack_exact(K, V, K8, V8, KSCALE, VSCALE, CENTER, VSUM8, N: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = b * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, WIDTH)
    row = h * (N * BLOCK) + t
    off = row[:, None] * WIDTH + d[None, :]
    k = tl.load(K + off).to(tl.float32) - tl.load(CENTER + h * WIDTH + d)[None, :]
    ki, ks = _quantize_rows(k)
    tl.store(K8 + off, ki)
    tl.store(KSCALE + row, ks)
    v = tl.load(V + off).to(tl.float32)
    vs = tl.load(VSCALE + h * WIDTH + d)
    vi = libdevice.rint(v / vs[None, :]).to(tl.int8)
    tl.store(V8 + (h * WIDTH + d[None, :]) * (N * BLOCK) + t[:, None], vi)
    tl.store(VSUM8 + (h * N + b) * WIDTH + d, tl.sum(vi.to(tl.int32), 0))


@triton.jit
def _online(q, qs, k, ks, v, vs, sum_v, live, m, denom, o):
    logits = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * qs[:, None] * ks[None, :]
    logits = tl.where(live[None, :], logits, -float('inf'))
    next_m = tl.maximum(m, tl.max(logits, 1))
    alpha = tl.exp2(m - next_m)
    p = tl.exp2(logits - next_m[:, None])
    # Center the unsigned probability in signed INT8, then add back the
    # constant offset in the product. This retains almost eight bits.
    p8 = (libdevice.rint(p * 254.).to(tl.int32) - 127).to(tl.int8)
    pv = (tl.dot(p8, v, out_dtype=tl.int32) + 127 * sum_v[None, :]).to(tl.float32) * vs[None, :]
    return next_m, denom * alpha + tl.sum(p, 1), tl.fma(o, alpha[:, None], pv)


@triton.jit
def _exact(Q, K, V, KSCALE, VSCALE, VSUM8, IDS, COUNTS, MP, LP, OP, MT, LT, OT, TOK, TCNT, OUT, BAD,
           T: tl.constexpr, N: tl.constexpr, H: tl.constexpr, G: tl.constexpr,
           QS: tl.constexpr, QH: tl.constexpr, AUG: tl.constexpr, SCALE: tl.constexpr):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.arange(0, BLOCK)
    d = tl.arange(0, WIDTH)
    t = qb * BLOCK + r
    q = tl.load(Q + t[:, None] * QS + h * QH + d[None, :], t[:, None] < T, 0).to(tl.bfloat16).to(tl.float32)
    qi, qs = _quantize_rows(q)
    qs *= SCALE
    vs = tl.load(VSCALE + h * WIDTH + d) * (1. / 254.)
    row = h * N + qb
    m0 = tl.load(MP + row)
    l0 = tl.load(LP + row)
    o0 = tl.load(OP + row * WIDTH + d)
    m = m0
    denom = l0
    group = h * G + qb // 2
    if AUG:
        m1 = tl.load(MT + group)
        l1 = tl.load(LT + group)
        o1 = tl.load(OT + group * WIDTH + d)
        m = tl.maximum(m0, m1)
        safe_m = tl.where(m == -float('inf'), 0., m)
        a = tl.exp2(m0 - safe_m)
        b = tl.exp2(m1 - safe_m)
        denom = l0 * a + l1 * b
        o0 = o0 * a + o1 * b
    m = tl.full((BLOCK,), 0., tl.float32) + m
    denom = tl.full((BLOCK,), 0., tl.float32) + denom
    o = tl.full((BLOCK, WIDTH), 0., tl.float32) + o0[None, :]

    base = h * (N * BLOCK)
    n = tl.load(COUNTS + row)
    for i in tl.range(0, n, num_stages=3):
        kb = tl.load(IDS + row * N + i)
        key = kb * BLOCK + r
        k = tl.load(K + (base + key[:, None]) * WIDTH + d[None, :])
        ks = tl.load(KSCALE + base + key)
        v = tl.load(V + (h * WIDTH + d[None, :]) * (N * BLOCK) + key[:, None])
        summed = tl.load(VSUM8 + (h * N + kb) * WIDTH + d)
        m, denom, o = _online(qi, qs, k, ks, v, vs, summed, key < T, m, denom, o)
    if AUG:
        count = tl.load(TCNT + group)
        for i in range(tl.cdiv(count, BLOCK)):
            slot = i * BLOCK + r
            live = slot < count
            key = tl.load(TOK + group * AUG + slot, live, 0)
            off = (base + key[:, None]) * WIDTH + d[None, :]
            k = tl.load(K + off, live[:, None], 0)
            ks = tl.load(KSCALE + base + key, live, 0)
            v = tl.load(V + (h * WIDTH + d[None, :]) * (N * BLOCK) + key[:, None], live[:, None], 0)
            summed = tl.sum(v.to(tl.int32), 0)
            m, denom, o = _online(qi, qs, k, ks, v, vs, summed, live, m, denom, o)

    val = (o / denom[:, None]).to(tl.bfloat16).to(tl.float32)
    _finite_flag(val, BAD, 8)
    tl.store(OUT + (t[:, None] * H + h) * WIDTH + d[None, :], val, t[:, None] < T)


class SolAttention:
    """One sparse layer; returns token-major FP32 output and a device error bitmask."""

    def __init__(self, tau, topk_ratio, token_aug):
        if not math.isfinite(tau) or not 0 <= topk_ratio < 1:
            raise ValueError("Sol requires a finite tau and a top-k ratio in [0, 1)")
        if not 0 <= token_aug <= 256 or token_aug % BLOCK.value:
            raise ValueError("Sol token augmentation must be a multiple of 64 in [0, 256]")
        self.tau = tau
        self.topk_ratio = topk_ratio
        self.aug = token_aug

    def __call__(self, q, k, v, sink, scale):
        block, width = BLOCK.value, WIDTH.value
        if (q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != width or not q.is_cuda
                or any(x.shape != q.shape or x.device != q.device or x.dtype != torch.float32
                       or x.stride(-1) != 1 for x in (q, k, v))):
            raise ValueError("H3 native Sol requires matching packed CUDA FP32 (1,H,T,128) views")
        _, heads, t, _ = q.shape
        n = triton.cdiv(t, block)
        if not 0 < t or not 0 <= sink <= n:
            raise ValueError("Sol requires a nonempty sequence and in-range sink blocks")
        log2scale = (width**-0.5 if scale is None else scale) * LOG2E
        g = triton.cdiv(n, 2)
        device = q.device
        bad = torch.zeros((), dtype=torch.int32, device=device)
        kc, vc = torch.empty((2, heads, n * block, width), dtype=torch.bfloat16, device=device).unbind()
        qmean, kmean, vsum, vmax = torch.empty((4, heads, n, width), dtype=torch.float32, device=device).unbind()
        _prepare[(n, heads)](q, k, v, kc, vc, qmean, kmean, vsum, vmax, bad, t, n,
                             q.stride(2), q.stride(1), k.stride(2), k.stride(1),
                             v.stride(2), v.stride(1), num_warps=4)

        # Center in the routing domain, not by rewriting the BF16 carrier.
        center = kmean.sum(1) * block
        if t % block:
            center.add_(kmean[:, -1], alpha=t % block - block)
        center.div_(t)
        kmean.sub_(center[:, None, :])
        proxy = torch.bmm(qmean, kmean.transpose(1, 2)).mul_(log2scale)
        if self.topk_ratio:
            free = n - sink
            keep = min(free - 1, max(1, round(free * self.topk_ratio)))
            threshold = (proxy[..., sink:].topk(keep, sorted=False).values.amin(-1) if keep > 0
                         else torch.full_like(qmean[..., 0], float('inf'), memory_format=torch.contiguous_format))
        else:
            variance = kmean.square().mean(1).unsqueeze(-1)
            threshold = torch.bmm(qmean.square(), variance).squeeze(-1)
            threshold.mul_(log2scale**2).add_(1e-6).sqrt_().mul_(self.tau)
        tracks = (heads, n)
        ids = torch.empty((*tracks, n), dtype=torch.int32, device=device)
        counts = torch.empty(tracks, dtype=torch.int32, device=device)
        mp, lp = torch.empty((2, *tracks), dtype=torch.float32, device=device).unbind()
        weights = torch.empty_like(proxy)
        # No promoted tokens are needed if every query is a sink query.
        aug = self.aug if sink < n else 0
        if aug:
            candidate = torch.empty((heads, g, n), dtype=torch.bool, device=device)
            reference = torch.empty((heads, g), dtype=torch.float32, device=device)
        else:
            candidate = reference = None
        _route[(n, heads)](proxy, threshold, ids, counts, mp, lp, weights, candidate, reference,
                            t, n, g, triton.next_power_of_2(n), sink, bool(aug), num_warps=4)
        op = torch.bmm(weights, vsum)
        del proxy, threshold, weights, vsum, kmean
        if aug:
            group_mean = qmean[:, ::2].clone(memory_format=torch.contiguous_format)
            group_mean[:, :n//2].add_(qmean[:, 1::2]).mul_(0.5)
            group_bf16 = group_mean.to(torch.bfloat16)
            group_mean.copy_(group_bf16)
            shift = torch.bmm(group_mean, center.unsqueeze(-1)).squeeze(-1).mul_(log2scale)
            tok = torch.empty((heads, g, aug), dtype=torch.int32, device=device)
            tcnt = torch.empty((heads, g), dtype=torch.int32, device=device)
            mt, lt = torch.empty((2, heads, g), dtype=torch.float32, device=device).unbind()
            ot = torch.empty((heads, g, width), dtype=torch.float32, device=device)
            head_step = max(1, TOKEN_SCORE_BYTES // (g * t * group_bf16.element_size()))
            for start in range(0, heads, head_step):
                stop = min(start + head_step, heads)
                scores = torch.bmm(group_bf16[start:stop], kc[start:stop, :t].transpose(1, 2))
                _promote[(g, stop-start)](scores, shift[start:stop], candidate, reference, tok, tcnt, mt, lt,
                                           t, n, g, triton.next_power_of_2(t), aug, log2scale, start,
                                           num_warps=8)
                torch.bmm(scores, vc[start:stop, :t], out=ot[start:stop], out_dtype=torch.float32)
                del scores
        else:
            tok = tcnt = mt = lt = ot = None
        # The centroid passes use BF16. Pack the exact phase's carriers
        # once using this layer's statistics; release BF16 before output.
        vscale = vmax.amax(1).mul_(1. / 127.).clamp_min_(1e-8)
        ki = torch.empty(kc.shape, dtype=torch.int8, device=device)
        vi = torch.empty((heads, width, n * block), dtype=torch.int8, device=device)
        kscale = torch.empty((heads, n * block), dtype=torch.float32, device=device)
        vsum8 = torch.empty((heads, n, width), dtype=torch.int32, device=device)
        _pack_exact[(n, heads)](kc, vc, ki, vi, kscale, vscale, center, vsum8, n, num_warps=4)
        del kc, vc
        out = torch.empty((1, t, heads, width), dtype=torch.float32, device=device)
        _exact[(n, heads)](q, ki, vi, kscale, vscale, vsum8, ids, counts,
                            mp, lp, op, mt, lt, ot, tok, tcnt, out, bad,
                            t, n, heads, g, q.stride(2), q.stride(1), aug, log2scale, num_warps=4)
        return out, bad
