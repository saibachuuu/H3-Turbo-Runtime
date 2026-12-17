"""Exercise the fused Ada base FFN against the independent stock INT8 path."""
import pytest
import torch
from comfy_kitchen.backends import cuda as native

from fc1_ada import INPUT, ROWS, WIDTH, fc1_active_ada
from fc1_pair import prepare_fc1_pair
from fc2_dual import DualActivationFC2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="Requires the qualified Ada INT8 path",
)
@torch.inference_mode()
def test_unadapted_fused_ffn_matches_stock():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(462)
    hidden = torch.randn((2 * ROWS, INPUT), device=device, generator=generator) * 0.25
    first = torch.randint(-4, 5, (2 * WIDTH, INPUT), dtype=torch.int8, device=device, generator=generator)
    second = torch.randint(-4, 5, (INPUT, WIDTH), dtype=torch.int8, device=device, generator=generator)
    first_scale = torch.linspace(0.007, 0.012, 2 * WIDTH, device=device)
    second_scale = torch.linspace(0.004, 0.009, INPUT, device=device)

    def linear(x, weight, scale, **kwargs):
        return native.int8_linear(x, weight, scale, convrot=True, convrot_groupsize=256,
                                  out_dtype=torch.float32, **kwargs)

    expected = torch.empty_like(hidden)
    for tile, out in zip(hidden.split(ROWS), expected.split(ROWS), strict=True):
        out.copy_(linear(linear(tile, first, first_scale), second, second_scale, input_act="swiglu"))
    quantized, scale = prepare_fc1_pair(hidden, 256)
    precise, fast = fc1_active_ada(quantized, scale, first, first_scale, None, None, native_quant=True)
    assert precise is None
    actual = torch.empty_like(expected)
    consumer = DualActivationFC2(second, second_scale, 256, torch.float32, None, None)
    for slot, tile in enumerate(fast.split(ROWS)):
        consumer.stage_dual(None, tile, slot)
    consumer.write_pair(actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
