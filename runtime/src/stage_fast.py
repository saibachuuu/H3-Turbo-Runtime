"""Ada fused H3 FFN backend, with caller-selected duration and Turbo recipe."""
from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import from_seconds
from model_assets import adapter_path, add_lora_arguments, model_filenames
from vae_precision import vae_flag_for_stage

CASE = Path(__file__).resolve().parents[1] / "models" / "manifest.json"


def load_case(condition_file, geometry):
    from conditioning import load_condition
    return load_condition(condition_file, geometry)


def sample(args, files):
    from comfy import model_management
    from comfy.ldm.minimax.model import time_shift_sigma
    from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
    from safetensors.torch import save_file

    import ffn_ada
    import qk_rope_writeback
    from lora_adapter import apply_streamed_adapter

    conditions, latent = load_case(args.condition, args.geometry)
    cast = model_management.unet_manual_cast

    def select_dtype(weight_dtype, device, supported_dtypes=(torch.float16, torch.bfloat16, torch.float32)):
        if weight_dtype is None and tuple(supported_dtypes) == (torch.bfloat16, torch.float32):
            return torch.float32
        return cast(weight_dtype, device, supported_dtypes)

    with patch.object(model_management, "unet_manual_cast", select_dtype):
        model, = nodes.UNETLoader().load_unet(files["dit"], "default")
    if model.model.get_dtype_inference() != torch.float32 or len(model.model.diffusion_model.blocks) != 50:
        raise RuntimeError("H3 checkpoint has an unexpected inference dtype or layer count")
    model.model.eval().requires_grad_(False)
    from recipe import load_recipe
    recipe = load_recipe(args.variant, args.recipe_file)
    video_shift, audio_shift = recipe["video_shift"], recipe["audio_shift"]
    model = MiniMaxH3SigmaShift.execute(model, video_shift, audio_shift).result[0]
    sigmas = BasicScheduler.execute(model, recipe["scheduler"], args.steps, 1).result[0]
    schedule = {"video": sigmas.tolist(), "audio": time_shift_sigma(sigmas, video_shift, audio_shift).tolist()}
    grid = [index / args.steps for index in range(args.steps, -1, -1)]
    expected = {"video": [video_shift*x/(1+(video_shift-1)*x) for x in grid],
                "audio": [audio_shift*x/(1+(audio_shift-1)*x) for x in grid]}
    for key, values in schedule.items():
        if recipe["scheduler"] == "simple" and any(abs(a-b)>1e-6 for a,b in zip(values, expected[key], strict=True)):
            raise RuntimeError(f"Sampler schedule differs from the selected recipe {schedule}")
    adapter_stats, dispatch, qk_events = {}, {}, []
    adapter = adapter_path(args, files)
    audio_diagnostics = {}
    with ExitStack() as stack:
        stack.enter_context(ffn_ada.install(dispatch))
        stack.enter_context(qk_rope_writeback.install(True, qk_events))
        names = stack.enter_context(apply_streamed_adapter(
            model, adapter, 1024, adapter_stats, require_all_ffn=adapter is not None))
        if os.getenv("H3_AUDIT_FAST_AUDIO") == "1":
            from audio_recovery import watch_audio_rows
            stack.enter_context(watch_audio_rows(model, True, audio_diagnostics))
        elif os.getenv("H3_FAST_AUDIO_GUARD", "1") != "0":
            from fast_audio_guard import guard_fast_audio_rows
            stack.enter_context(guard_fast_audio_rows(model, audio_diagnostics))
        if args.sol_tau is not None:
            import sol_override
            dense_steps = {part.strip() for part in args.sol_dense_steps.split(",") if part.strip()}
            sparse_sigmas = [schedule["video"][index] for index in range(args.steps)
                             if str(index) not in dense_steps and schedule["video"][index] > 0.0]
            if not sparse_sigmas:
                raise RuntimeError("Sol core enabled but every requested step stays dense")
            sparse_blocks = ({int(part.strip()) for part in args.sol_blocks.split(",") if part.strip()} or None)
            sol_summary = stack.enter_context(sol_override.install(
                model, args.sol_tau, sparse_sigmas, args.sol_aug, dispatch,
                topk_ratio=args.sol_topk, sparse_blocks=sparse_blocks, backend=args.sol_backend))
        else:
            sol_summary = None
        guider = BasicGuider.execute(model, conditions).result[0]
        euler = KSamplerSelect.execute(recipe["sampler"]).result[0]
        noise = RandomNoise.execute(args.seed).result[0]
        output = SamplerCustomAdvanced.execute(noise, guider, euler, sigmas, latent).result[0]
    if audio_diagnostics:
        print("H3_FAST_AUDIO_DIAGNOSTIC", audio_diagnostics, flush=True)
    touches = adapter_stats["calls"]
    if set(touches) != names or any(count != (args.steps if key.startswith("diffusion_model.blocks.") else 1)
                                   for key, count in touches.items()):
        raise RuntimeError("LoRA 路径与验收配置不一致")
    if len(qk_events) != args.steps * 50 or not dispatch.get("fused_pairs"):
        raise RuntimeError("The expected Q/K or FFN optimization path was not executed")
    if sol_summary is not None:
        sol_summary = dict(sol_summary, sparse_calls=dispatch.get("sol_sparse_calls", 0),
                            dense_calls=dispatch.get("sol_dense_calls", 0))
        requested = len(sol_summary["sparse_sigmas"]) * len(sol_summary.get("sparse_blocks") or range(50))
        if (sol_summary["sparse_calls"] != requested
                or sol_summary["dense_calls"] != args.steps * 50 - requested):
            raise RuntimeError("The sol core did not run on exactly the requested steps and blocks")
    shapes = args.geometry.shapes
    parts = {name: value.cpu().contiguous() for name, value in zip(shapes, output["samples"].unbind(), strict=True)}
    for name, tensor in parts.items():
        if tuple(tensor.shape) != shapes[name] or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} 潜变量形状、精度或有限性检查失败")
    save_file(parts, str(args.out / "latents.safetensors"))
    return {"steps": args.steps, "schedule": schedule, "ffn": dispatch, "qk_calls": len(qk_events),
            "lora_enabled": adapter is not None,
            "sol": sol_summary, "audio_diagnostics": audio_diagnostics,
            "latent_sha256": {key: hashlib.sha256(memoryview(value.numpy())).hexdigest() for key,value in parts.items()}}


def video(args, files):
    from av_pipeline import decode_video
    return decode_video(args, files, geometry=args.geometry)


def audio(args, files):
    from av_pipeline import decode_audio
    return decode_audio(args, files)


def main():
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("sample", "video", "audio"))
    for option in ("comfy", "models", "condition", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--variant", choices=("fl2va", "ref2va"), default="fl2va")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output-fps", type=int, default=24)
    add_lora_arguments(parser)
    parser.add_argument("--recipe-file", type=Path)
    parser.add_argument("--reserve-vram", type=float, default=None)
    parser.add_argument("--sol-tau", type=float, default=None,
                        help="Sol-Attn routing threshold; setting it enables the sparse attention core")
    parser.add_argument("--sol-topk", type=float, default=0.0,
                        help="When nonzero, keep this fraction of key blocks exactly (SLA mode) instead of the tau threshold")
    parser.add_argument("--sol-aug", type=int, default=256,
                        help="Extra top-scoring tokens each query block attends beyond its routed blocks")
    parser.add_argument("--sol-backend", choices=("compiled", "native"), default="compiled",
                        help="Use the compiled Sol reference or the local Triton implementation")
    parser.add_argument("--sol-dense-steps", default="0",
                        help="Comma-separated step indices that stay dense while the sol core is on")
    parser.add_argument("--sol-blocks", default="",
                        help="Optional comma-separated whitelist of block indices that run sparse; empty means all")
    args = parser.parse_args()
    if args.sol_backend == "native" and args.sol_tau is None:
        parser.error("--sol-backend native requires --sol-tau")
    args.geometry = from_seconds(args.duration, width=args.width, height=args.height,
                                 output_fps=args.output_fps)

    sys.path.insert(1, str(args.comfy))
    sys.argv = [sys.argv[0], "--fp16-unet", vae_flag_for_stage(args.stage), "--reserve-vram",
                str(4.5 if args.reserve_vram is None else args.reserve_vram), "--disable-xformers",
                "--disable-pinned-memory", "--use-ck-attention", "--disable-dynamic-vram"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    global torch, nodes
    import torch
    import nodes

    torch.set_num_threads(2)
    files = model_filenames(json.loads(CASE.read_text()), args.variant)
    for category in ("diffusion_models", "vae"):
        folder_paths.add_model_folder_path(category, str(args.models), is_default=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    operations = {"sample": sample, "video": video, "audio": audio}
    with torch.inference_mode():
        summary = operations[args.stage](args, files)
    torch.cuda.synchronize()
    summary.update(wall_s=perf_counter()-start, device=torch.cuda.get_device_name(),
                   peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (args.out / f"{args.stage}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.stage} 完成")


if __name__ == "__main__":
    main()
