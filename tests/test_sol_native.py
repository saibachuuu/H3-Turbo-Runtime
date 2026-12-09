"""Compare the native kernel with a small independent Sol attention oracle."""
import math

import pytest
import torch

from sol_native import SolAttention


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="native Sol needs CUDA")


def inputs(seq, heads):
    rnd = torch.Generator().manual_seed(93)
    packed = torch.randn((1, seq, 3*heads, 128), generator=rnd) * 1.75
    return [x.transpose(1, 2) for x in packed.cuda().split(heads, dim=2)]


def oracle(qkv, sink, tau, ratio, aug):
    q, k, v = (x[0].cpu().bfloat16().float() for x in qkv)
    t, d = q.shape[-2:]
    ids = torch.arange(t) // 64
    n = int(ids[-1]) + 1
    length = torch.bincount(ids)
    k = k - k.mean(1, keepdim=True)

    def pool(x):
        return torch.stack([x[:, ids == i].mean(1) for i in range(n)], 1)

    qc, kc, vc = pool(q), pool(k), pool(v)
    s = math.log2(math.e) / math.sqrt(d)
    proxy = qc @ kc.mT * s
    if ratio:
        keep = min(n-sink-1, max(1, round(ratio*(n-sink))))
        threshold = proxy[..., sink:].topk(keep).values[..., -1:] if keep > 0 else torch.inf
    else:
        threshold = tau * ((qc.square() * kc.square().mean(1, keepdim=True)).sum(-1, keepdim=True)*s*s + 1e-6).sqrt()
    b = torch.arange(n)
    exact = (proxy >= threshold) | (b < sink) | (b[:, None] < sink) | ((b - b[:, None]).abs() <= 1)
    y = torch.empty_like(q)
    for h in range(q.shape[0]):
        for i in range(n):
            routed = exact[h, i]
            blocks = ~routed
            exact_tokens = routed[ids]
            fv = v[h]
            if aug:
                pair = slice(i // 2 * 2, i // 2 * 2 + 2)
                candidates = ~exact[h, pair].any(0)
                token_logits = (qc[h, pair].mean(0) @ k[h].T) * s
                candidate_tokens = candidates[ids]
                blocks = blocks & ~candidates
                if candidate_tokens.any():
                    relative = token_logits - proxy[h, pair, :][:, candidates].max() + 8
                    bins = torch.where(relative < 24, relative*4, 96+(relative-24)/2).floor().long().clamp(0,127)
                    count = torch.bincount(bins[candidate_tokens & (relative >= 0)], minlength=128)
                    admitted = count.flip(0).cumsum(0).flip(0) <= aug
                    promoted = candidate_tokens & (relative >= 0) & admitted[bins]
                    exact_tokens = exact_tokens | promoted
                    tail = candidate_tokens & ~promoted
                else:
                    tail = candidate_tokens
            else:
                tail = torch.zeros(t, dtype=torch.bool)
                token_logits = torch.zeros(t)
            rows = q[h, ids == i]
            logits = torch.cat((rows @ k[h, exact_tokens].T * s,
                                (proxy[h, i, blocks] + length[blocks].float().log2()).expand(len(rows), -1),
                                token_logits[tail].expand(len(rows), -1)), dim=1)
            values = torch.cat((fv[exact_tokens], vc[h, blocks], fv[tail]))
            y[h, ids == i] = (logits * math.log(2)).softmax(-1) @ values
    return y.transpose(0, 1).unsqueeze(0)


@pytest.mark.parametrize('ratio,aug,sink', [(0, 0, 1), (0, 64, 1), (0.35, 0, 1), (0.35, 64, 1), (0, 64, 7)])
def test_matches_sol_mathematics_on_ragged_sequence(ratio, aug, sink):
    qkv = inputs(399, 2)
    tau = 2.4
    expected = oracle(qkv, sink, tau, ratio, aug)
    actual, bad = SolAttention(tau, ratio, aug)(*qkv, sink, None)
    assert bad.item() == 0
    error = actual.cpu() - expected
    # The ideal oracle has no carrier quantization. Bound both relative
    # L2 and the worst individual error on deliberately sharp logits.
    assert error.norm() / expected.norm() < 0.03
    assert error.abs().amax() < 0.2


def test_promoted_tokens_use_individual_queries_without_double_counting():
    q = torch.zeros((1, 1, 399, 128))
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    q[:, :, :128, 0] = 4
    q[:, :, :32, 0] = 8
    k[:, :, 256:272, 0] = 16
    k[:, :, 272:320, 0] = -16 / 3
    v[:, :, 256:272, 0] = 2
    promoted = oracle((q, k, v), 0, 20, 0, 64)
    pooled = oracle((q, k, v), 0, 20, 0, 0)
    assert (promoted - pooled).abs().amax() > 0.2
    actual, bad = SolAttention(20, 0, 64)(q.cuda(), k.cuda(), v.cuda(), 0, None)
    assert bad.item() == 0
    torch.testing.assert_close(actual.cpu(), promoted, atol=0.025, rtol=0.016)


@pytest.mark.parametrize('component,value,bit', [(0, float('nan'), 1), (1, float('inf'), 2), (2, -float('inf'), 4)])
def test_reports_non_finite_activation(component, value, bit):
    qkv = inputs(97, 1)
    qkv[component][0, 0, 96, 7] = value
    _, bad = SolAttention(1.3, 0, 0)(*qkv, 1, None)
    assert bad.item() & bit
