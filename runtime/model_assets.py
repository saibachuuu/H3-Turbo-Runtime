"""Select an H3 backbone, its optional LoRA, and the shared VAEs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = ("fl2va", "ref2va")


def selected_weights(manifest, variant="fl2va"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown H3 model variant: {variant}")
    if variant == "fl2va":
        return list(manifest["weights"])
    overrides = json.loads((ROOT / "models" / "ref2va.json").read_text())["weights"]
    by_id = {entry["id"]: entry for entry in overrides}
    return [by_id.get(entry["id"], entry) for entry in manifest["weights"]]


def model_filenames(manifest, variant="fl2va"):
    return {entry["id"]: entry["name"] for entry in selected_weights(manifest, variant)}


def add_lora_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adapter", type=Path, help="Replace the bundled Turbo LoRA with a compatible safetensors file")
    group.add_argument("--no-lora", action="store_true", help="Run the selected backbone without any LoRA")


def adapter_path(args, files):
    if args.no_lora:
        return None
    return args.adapter if args.adapter is not None else args.models / files["lora"]
