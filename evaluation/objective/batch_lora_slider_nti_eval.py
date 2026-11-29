#!/usr/bin/env python3
from __future__ import annotations
import gc
import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
from audioldm2_slider.trainer import LoRASliderTrainer, TrainerConfig
from audioldm2_slider.lora import LoRAConfig, LoRALinear, set_all_lora_multipliers
from audioldm2_slider.diffusion import predict_eps_cfg
from audioldm2_slider.utils import decode_latents_to_audio, peak_normalize, save_wav


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Batch listening evaluation for AudioLDM2 LoRA sliders. "
            "Given a folder of wav files, it encodes/inverts them, optionally runs per-instance NTI, "
            "then saves slider edits for several LoRA strengths."
        )
    )

    p.add_argument("--model_path", required=True, help="Local AudioLDM2 model path.")
    p.add_argument("--lora_checkpoint", required=True, help="Path to exported LoRA checkpoint .pt.")
    p.add_argument("--input_folder", required=True, help="Folder containing input .wav files.")
    p.add_argument("--output_folder", required=True, help="Folder where edited wavs and caches are saved.")

    p.add_argument("--max_samples", type=int, default=200, help="Maximum number of wav files to process.")
    p.add_argument("--shuffle", action="store_true", help="Randomly sample wav files instead of taking sorted first N.")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_target_keywords", nargs="+", default=["to_q", "to_k", "to_v", "to_out.0"])

    p.add_argument("--train_steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--invert_prompt", default="")

    p.add_argument("--strengths", nargs="+", type=float, default=[-3.0, -1.0, -0.5, 0.5, 1.0, 3.0])

    p.add_argument(
        "--training_regime",
        choices=["prompt", "prompt_free_paired"],
        default="prompt_free_paired",
        help="Controls which conditioning branch is used for slider inference.",
    )
    p.add_argument("--prompt_target", default="")
    p.add_argument("--prompt_neutral", default="")
    p.add_argument("--prompt_piano", default="")
    p.add_argument("--prompt_guitar", default="")

    # NTI is enabled by default because this script is meant for NTI listening eval.
    p.add_argument("--no_nti", action="store_true", help="Disable NTI and run exactly like ordinary slider inference.")
    p.add_argument("--nti_cache_dir", default=None, help="Where to save/load NTI cache. Default: output_folder/nti_cache")
    p.add_argument("--nti_inner_steps", type=int, default=5)
    p.add_argument("--nti_lr", type=float, default=1e-2)
    p.add_argument("--nti_prompt", default="")
    p.add_argument("--nti_optimize", choices=["pu", "gu", "both"], default="gu")
    p.add_argument("--nti_overwrite", action="store_true")

    p.add_argument("--latent_cache_dir", default=None, help="Where to save/load z0/zT cache. Default: output_folder/latent_cache")
    p.add_argument("--save_original", action="store_true", help="Also save normalized original wavs in each output subfolder.")
    p.add_argument("--strict_lora_load", action="store_true", help="Fail if LoRA checkpoint keys do not perfectly match.")

    return p.parse_args()


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w\-\.]+", "_", str(name))
    return name.strip("_").lower()


def strength_tag(s: float) -> str:
    tag = f"{round(float(s), 3):+g}"
    return tag.replace("+", "p").replace("-", "m").replace(".", "d")


def list_wavs(input_folder: Path, max_samples: int, shuffle: bool, seed: int) -> list[Path]:
    wavs = sorted(input_folder.rglob("*.wav"))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(wavs)
    if max_samples is not None and max_samples > 0:
        wavs = wavs[:max_samples]
    return wavs


def load_exported_lora_checkpoint_into_unet(unet, checkpoint_path, strict=False, verbose=True):
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu")

    # Some training-state checkpoints wrap the exported LoRA state.
    if isinstance(state, dict) and "lora_state_dict" in state:
        state = state["lora_state_dict"]

    num_loaded = 0
    missing = []
    wrong_shape = []
    modules = dict(unet.named_modules())

    for key, value in state.items():
        if key.endswith(".lora_A.weight"):
            module_name = key[: -len(".lora_A.weight")]
            sub_name = "lora_A"
        elif key.endswith(".lora_B.weight"):
            module_name = key[: -len(".lora_B.weight")]
            sub_name = "lora_B"
        else:
            continue

        if module_name not in modules:
            missing.append(key)
            continue

        module = modules[module_name]
        if not isinstance(module, LoRALinear):
            missing.append(key)
            continue

        target = getattr(module, sub_name).weight
        if tuple(target.shape) != tuple(value.shape):
            wrong_shape.append((key, tuple(value.shape), tuple(target.shape)))
            continue

        target.data.copy_(value.to(device=target.device, dtype=target.dtype))
        num_loaded += 1

    if verbose:
        print(f"Loaded {num_loaded} LoRA tensors from {checkpoint_path}")
        if missing:
            print(f"[WARN] Missing targets for {len(missing)} keys")
            for x in missing[:10]:
                print("  ", x)
        if wrong_shape:
            print(f"[WARN] Shape mismatches for {len(wrong_shape)} keys")
            for x in wrong_shape[:10]:
                print("  ", x)

    if strict and (missing or wrong_shape or num_loaded == 0):
        raise RuntimeError("LoRA checkpoint did not load cleanly.")

    return {"num_loaded": num_loaded, "missing": missing, "wrong_shape": wrong_shape}


def count_lora_modules(unet) -> dict:
    num_modules = 0
    sum_abs_a = 0.0
    sum_abs_b = 0.0
    for _, module in unet.named_modules():
        if isinstance(module, LoRALinear):
            num_modules += 1
            sum_abs_a += float(module.lora_A.weight.abs().mean().item())
            sum_abs_b += float(module.lora_B.weight.abs().mean().item())
    return {
        "num_modules": num_modules,
        "mean_abs_A": sum_abs_a / max(num_modules, 1),
        "mean_abs_B": sum_abs_b / max(num_modules, 1),
    }


def save_audio(path: Path, wav, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    sf.write(str(path), wav, sr)


def move_branch_to_device(branch, device: torch.device | str):
    out = []
    for x in branch:
        if torch.is_tensor(x):
            if x.dtype.is_floating_point:
                out.append(x.to(device=device, dtype=torch.float32))
            else:
                out.append(x.to(device=device))
        else:
            out.append(x)
    return tuple(out)


def get_inference_branch(trainer: LoRASliderTrainer, direction: int):
    if trainer.config.training_regime == "prompt_free_paired":
        return trainer.empty_branch
    return trainer._get_prompt_triplet(direction)["target"]


@torch.no_grad()
def forward_edit_with_optional_nti(
    trainer: LoRASliderTrainer,
    zT: torch.Tensor,
    direction: int,
    lora_strength: float,
    nti_payload: Optional[dict] = None,
) -> torch.Tensor:
    pipe = trainer.pipe
    pipe.unet.to(pipe.device, dtype=torch.float32)
    pipe.unet.eval()

    branch = get_inference_branch(trainer, direction)
    pt, am, gt, pu_base, amu, gu_base = move_branch_to_device(branch, pipe.device)

    x = zT.to(pipe.device, dtype=torch.float32)
    set_all_lora_multipliers(pipe.unet, float(lora_strength))

    for i in range(len(trainer.timesteps) - 1):
        t = trainer.timesteps[i]
        pu = pu_base
        gu = gu_base

        if nti_payload is not None:
            step_item = nti_payload["per_step"][int(i)]
            if step_item.get("pu", None) is not None:
                pu = step_item["pu"].to(device=pipe.device, dtype=torch.float32)
            if step_item.get("gu", None) is not None:
                gu = step_item["gu"].to(device=pipe.device, dtype=torch.float32)

        eps = predict_eps_cfg(
            pipe,
            x,
            t,
            pu,
            pt,
            amu,
            am,
            gu,
            gt,
            trainer.config.train_cfg_scale,
            force_cpu_unet=False,
            cpu_grad_mode=False,
        )
        x = pipe.scheduler.step(eps, t, x, **trainer.extra_step_kwargs).prev_sample

    return x


def main() -> None:
    args = parse_args()

    input_folder = Path(args.input_folder)
    output_folder = Path(args.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    wav_paths = list_wavs(input_folder, args.max_samples, args.shuffle, args.seed)
    if len(wav_paths) == 0:
        raise RuntimeError(f"No .wav files found in {input_folder}")

    print(f"Found {len(wav_paths)} wav files to process.")
    print(f"Output folder: {output_folder.resolve()}")

    latent_cache_dir = Path(args.latent_cache_dir) if args.latent_cache_dir else output_folder / "latent_cache"
    nti_cache_dir = Path(args.nti_cache_dir) if args.nti_cache_dir else output_folder / "nti_cache"
    use_nti = not args.no_nti

    print("Loading editor...")
    editor_cfg = EditorConfig(
        model_path=args.model_path,
        target_audio_length_s=args.target_audio_length_s,
        steps=args.train_steps,
        max_new_tokens=args.max_new_tokens,
    )
    editor = AudioLDM2Editor(editor_cfg)

    print("Injecting LoRA...")
    lora_cfg = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_keywords=args.lora_target_keywords,
    )
    editor.inject_lora(lora_cfg, verbose=True)

    print("Loading LoRA checkpoint...")
    lora_info = load_exported_lora_checkpoint_into_unet(
        editor.pipe.unet,
        args.lora_checkpoint,
        strict=args.strict_lora_load,
        verbose=True,
    )
    lora_stats = count_lora_modules(editor.pipe.unet)
    print("LoRA stats:", lora_stats)

    trainer_cfg = TrainerConfig(
        training_regime=args.training_regime,
        prompt_target=args.prompt_target,
        prompt_neutral=args.prompt_neutral,
        prompt_piano=args.prompt_piano,
        prompt_guitar=args.prompt_guitar,
        train_audio_length_s=args.target_audio_length_s,
        train_cfg_scale=args.cfg_scale,
        train_steps=args.train_steps,
        train_max_new_tokens=args.max_new_tokens,
        num_epochs=1,
        use_null_text_optimization=use_nti,
        nti_cache_dir_name=str(nti_cache_dir),
        nti_inner_steps=args.nti_inner_steps,
        nti_lr=args.nti_lr,
        nti_prompt=args.nti_prompt,
        nti_optimize=args.nti_optimize,
        nti_overwrite=args.nti_overwrite,
    )
    trainer = LoRASliderTrainer(editor, trainer_cfg)

    samples = [
        {
            "source_path": str(p),
            "target_path": None,
            "direction": +1,
            "song": "batch_eval",
            "segment": p.name,
        }
        for p in wav_paths
    ]

    print("Precomputing/loading latent cache...")
    trainer.precompute_latent_cache(
        samples,
        invert_prompt=args.invert_prompt,
        cache_dir=latent_cache_dir,
        store_wav=True,
        overwrite=False,
    )

    if use_nti:
        print("\nPrecomputing/loading NTI cache...")
        print(f"NTI cache dir:    {nti_cache_dir}")
        print(f"NTI inner steps:  {args.nti_inner_steps}")
        print(f"NTI lr:           {args.nti_lr}")
        print(f"NTI optimize:     {args.nti_optimize}")
        print(f"NTI prompt:       {repr(args.nti_prompt)}")
        trainer.precompute_null_text_cache(
            samples,
            cache_dir=nti_cache_dir,
            overwrite=args.nti_overwrite,
        )
    else:
        print("NTI disabled; ordinary slider inference will be used.")

    print("\nRendering slider outputs...")
    manifest = {
        "model_path": args.model_path,
        "lora_checkpoint": args.lora_checkpoint,
        "lora_info": lora_info,
        "lora_stats": lora_stats,
        "use_nti": use_nti,
        "strengths": args.strengths,
        "items": [],
    }

    for p in tqdm(wav_paths, desc="Rendering files"):
        item = trainer.latent_cache[str(p)]
        stem = safe_name(p.stem)
        item_dir = output_folder / stem
        item_dir.mkdir(parents=True, exist_ok=True)

        wav_orig = item.get("wav")
        sr = item["sr"]
        if wav_orig is None:
            wav_orig, sr = trainer.get_audio_for_path(str(p))

        if args.save_original:
            save_audio(item_dir / f"{stem}_original.wav", wav_orig, sr)

        zT = item["zT"].to(editor.pipe.device, dtype=torch.float32)
        wav_len = int(item["wav_len"])
        nti_payload = item.get("nti", None) if use_nti else None

        rendered = []
        for s in args.strengths:
            direction = +1 if float(s) >= 0 else -1
            z0_edit = forward_edit_with_optional_nti(
                trainer,
                zT,
                direction=direction,
                lora_strength=float(s),
                nti_payload=nti_payload,
            )
            wav_edit = decode_latents_to_audio(editor.pipe, z0_edit, wav_len=wav_len)
            out_path = item_dir / f"{stem}_slider_s{strength_tag(float(s))}.wav"
            save_audio(out_path, peak_normalize(wav_edit), sr)
            rendered.append({"strength": float(s), "path": str(out_path)})

            del z0_edit, wav_edit
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        manifest["items"].append({"input": str(p), "output_dir": str(item_dir), "renders": rendered})

    manifest_path = output_folder / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Done.")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
