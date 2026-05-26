#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception:
    safe_load_file = None
    safe_save_file = None

from diffusers.models.transformers import EPGTransformer2DModel
from diffusers.schedulers import EPGRepresentationKarrasScheduler


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "epg-xl": {
        "image_size": 256,
        "patch_size": 16,
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "decoder_depth": 12,
        "decoder_embed_dim": 1584,
        "decoder_num_heads": 22,
    },
    "epg-xxl": {
        "image_size": 256,
        "patch_size": 16,
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "decoder_depth": 12,
        "decoder_embed_dim": 1920,
        "decoder_num_heads": 16,
    },
    "epg-g": {
        "image_size": 256,
        "patch_size": 16,
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "decoder_depth": 12,
        "decoder_embed_dim": 2688,
        "decoder_num_heads": 21,
    },
    "epg-l-256": {
        "image_size": 256,
        "patch_size": 16,
        "embed_dim": 1024,
        "depth": 16,
        "num_heads": 16,
        "decoder_depth": 16,
        "decoder_embed_dim": 1024,
        "decoder_num_heads": 16,
    },
    "epg-l-512": {
        "image_size": 512,
        "patch_size": 32,
        "embed_dim": 1024,
        "depth": 16,
        "num_heads": 16,
        "decoder_depth": 16,
        "decoder_embed_dim": 1024,
        "decoder_num_heads": 16,
    },
}


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to convert .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model", "module", "nnet_ema", "nnet"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
    cleaned = {}
    prefixes = ("model.", "module.", "transformer.", "nnet_ema.", "nnet.")
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def _write_model_index(output_dir: Path):
    model_index = {
        "_class_name": "EPGPipeline",
        "_diffusers_version": "0.30.1",
        "scheduler": ["diffusers", "EPGRepresentationKarrasScheduler"],
        "transformer": ["diffusers", "EPGTransformer2DModel"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as handle:
        json.dump(model_index, handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original EPG checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True, help="Path to nnet_ema.pth or compatible checkpoint.")
    parser.add_argument("--output", required=True, help="Output Diffusers model directory.")
    parser.add_argument("--model-size", choices=sorted(MODEL_PRESETS), default="epg-xl")
    parser.add_argument("--prediction-target", choices=["x0", "edm"], default="x0")
    parser.add_argument("--sampler", choices=["heun", "euler", "onestep"], default="heun")
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"

    state_dict = _load_state_dict(args.checkpoint)
    config = {
        "in_channels": args.in_channels,
        "num_classes": args.num_classes,
        **MODEL_PRESETS[args.model_size],
    }

    if args.check_load:
        model = EPGTransformer2DModel(**config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, {"_class_name": "EPGTransformer2DModel", **config})
    _save_weights(transformer_dir, state_dict, args.safe_serialization)
    _save_config(
        scheduler_dir,
        {
            "_class_name": "EPGRepresentationKarrasScheduler",
            "prediction_target": args.prediction_target,
            "sampler": args.sampler,
        },
    )
    _write_model_index(output_dir)
    print(f"Saved Diffusers-style EPG pipeline to {output_dir}")


if __name__ == "__main__":
    main()
