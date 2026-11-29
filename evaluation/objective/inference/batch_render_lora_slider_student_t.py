#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
from audioldm2_slider.lora import LoRAConfig, LoRALinear, set_all_lora_multipliers
from audioldm2_slider.prompts import encode_prompt_fixed
from audioldm2_slider.diffusion import predict_eps_cfg
from audioldm2_slider.utils import decode_latents_to_audio, peak_normalize


# -----------------------------
# Small utilities
# -----------------------------

def safe_stem(name: str) -> str:
    name = Path(name).stem
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    return name.strip("_") or "audio"


def strength_tag(x: float) -> str:
    # -2.3456 -> m2d346 ; +0.5 -> p0d5
    x = float(x)
    s = f"{x:+.6g}"
    return s.replace("+", "p").replace("-", "m").replace(".", "d")


def save_wav(path: Path, wav: np.ndarray, sr: int, normalize: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if normalize:
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1.0:
            wav = wav / peak
    sf.write(str(path), wav, int(sr))


def list_audio_files(folder: Path, exts: Iterable[str] = (".wav", ".flac", ".mp3", ".ogg")) -> list[Path]:
    exts = {e.lower() for e in exts}
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def sample_audio_paths(paths: list[Path], n: int, seed: int, random_sample: bool) -> list[Path]:
    if n <= 0 or n >= len(paths):
        return paths
    if not random_sample:
        return paths[:n]
    rng = random.Random(seed)
    return sorted(rng.sample(paths, n))


def sample_student_t_alphas(n: int, df: float, scale: float, seed: int, clip_abs: Optional[float]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = rng.standard_t(df=df, size=n).astype(np.float32) * float(scale)
    if clip_abs is not None and clip_abs > 0:
        vals = np.clip(vals, -float(clip_abs), float(clip_abs))
    return vals


# -----------------------------
# LoRA checkpoint loading
# -----------------------------

def load_exported_lora_checkpoint_into_unet(unet, checkpoint_path: str | Path, strict: bool = True, verbose: bool = True):
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu")

    # Some training-state checkpoints wrap the exported LoRA dict.
    if isinstance(state, dict) and "lora_state_dict" in state:
        state = state["lora_state_dict"]

    modules = dict(unet.named_modules())
    num_loaded = 0
    missing = []
    wrong_shape = []

    for key, value in state.items():
        if key.endswith(".lora_A.weight"):
            module_name = key[: -len(".lora_A.weight")]
            sub_name = "lora_A"
        elif key.endswith(".lora_B.weight"):
            module_name = key[: -len(".lora_B.weight")]
            sub_name = "lora_B"
        else:
            continue

        module = modules.get(module_name, None)
        if module is None or not isinstance(module, LoRALinear):
            missing.append(key)
            continue

        target = getattr(module, sub_name).weight
        if tuple(target.shape) != tuple(value.shape):
            wrong_shape.append((key, tuple(value.shape), tuple(target.shape)))
            continue

        target.data.copy_(value.to(device=target.device, dtype=target.dtype))
        num_loaded += 1

    if verbose:
        print(f"[LoRA] Loaded {num_loaded} tensors from {checkpoint_path}")
        if missing:
            print(f"[LoRA][WARN] Missing targets for {len(missing)} keys")
            for x in missing[:10]:
                print("  ", x)
            if len(missing) > 10:
                print(f"  ... and {len(missing) - 10} more")
        if wrong_shape:
            print(f"[LoRA][WARN] Shape mismatches for {len(wrong_shape)} keys")
            for x in wrong_shape[:10]:
                print("  ", x)
            if len(wrong_shape) > 10:
                print(f"  ... and {len(wrong_shape) - 10} more")

    if strict and (missing or wrong_shape):
        raise RuntimeError("LoRA checkpoint did not load cleanly. Use --no_strict_lora if you want to inspect.")

    return {"num_loaded": num_loaded, "missing": missing, "wrong_shape": wrong_shape}


def lora_stats(unet) -> dict:
    n = 0
    a_abs = 0.0
    b_abs = 0.0
    for _, module in unet.named_modules():
        if isinstance(module, LoRALinear):
            n += 1
            a_abs += float(module.lora_A.weight.detach().abs().mean().item())
            b_abs += float(module.lora_B.weight.detach().abs().mean().item())
    return {
        "num_lora_modules": n,
        "mean_abs_A": a_abs / max(n, 1),
        "mean_abs_B": b_abs / max(n, 1),
    }


# -----------------------------
# Rendering
# -----------------------------

def move_branch_to_device(branch, device):
    out = []
    for x in branch:
        if isinstance(x, torch.Tensor):
            out.append(x.to(device=device, dtype=torch.float32))
        else:
            out.append(x)
    return tuple(out)


@torch.no_grad()
def forward_from_zT_with_prompt(
    pipe,
    zT: torch.Tensor,
    prompt: str,
    cfg_scale: float,
    steps: int,
    max_new_tokens: int,
    lora_multiplier: float = 0.0,
    show_progress: bool = False,
):
    """
    Generic AudioLDM2 forward denoising from an already-inverted zT.

    - lora_multiplier=0.0 gives a prompt-only baseline where LoRA has no effect.
    - prompt_target + non-zero lora_multiplier gives slider outputs.
    """
    pipe.unet.to(pipe.device, dtype=torch.float32)
    pipe.unet.eval()

    pipe.scheduler.set_timesteps(int(steps), device=pipe.device)
    timesteps = pipe.scheduler.timesteps
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator=None, eta=0.0)

    branch = encode_prompt_fixed(
        pipe,
        prompt,
        negative_prompt="",
        max_new_tokens=int(max_new_tokens),
    )
    pt, am, gt, pu, amu, gu = move_branch_to_device(branch, pipe.device)

    set_all_lora_multipliers(pipe.unet, float(lora_multiplier))

    x = zT.to(pipe.device, dtype=torch.float32)
    iterator = range(len(timesteps) - 1)
    if show_progress:
        iterator = tqdm(iterator, desc=f"denoise alpha={lora_multiplier:+.3f}", leave=False)

    for i in iterator:
        t = timesteps[i]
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
            cfg_scale,
            force_cpu_unet=False,
            cpu_grad_mode=False,
        )
        x = pipe.scheduler.step(eps, t, x, **extra_step_kwargs).prev_sample

    return x


def render_one_audio(
    editor: AudioLDM2Editor,
    audio_path: Path,
    out_dir: Path,
    alphas: np.ndarray,
    prompt_target: str,
    prompt_positive: str,
    prompt_negative: str,
    steps: int,
    cfg_scale: float,
    max_new_tokens: int,
    save_original: bool,
    skip_existing: bool,
    show_inner_progress: bool,
):
    source_name = safe_stem(audio_path.name)
    source_dir = out_dir / source_name
    lora_dir = source_dir / "lora_slider"
    prompt_dir = source_dir / "prompt_only"
    meta_path = source_dir / "metadata.json"

    expected_last = lora_dir / f"alpha_{len(alphas)-1:03d}_s{strength_tag(float(alphas[-1]))}.wav"
    if skip_existing and expected_last.exists() and (prompt_dir / "positive_prompt_only.wav").exists() and (prompt_dir / "negative_prompt_only.wav").exists():
        print(f"[SKIP] {audio_path} already appears rendered.")
        return

    print(f"\n[Audio] {audio_path}")
    encoded = editor.encode_and_invert_audio(str(audio_path), invert_prompt="")
    wav_orig = encoded["wav"]
    sr = int(encoded["sr"])
    wav_len = int(encoded["wav_len"])
    zT = encoded["zT"].to(editor.pipe.device, dtype=torch.float32)

    source_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)

    if save_original:
        save_wav(source_dir / "original.wav", wav_orig, sr)

    rows = []

    # Prompt-only baselines: LoRA multiplier exactly zero, condition is positive/negative prompt.
    baselines = [
        ("positive", prompt_positive, prompt_dir / "positive_prompt_only.wav"),
        ("negative", prompt_negative, prompt_dir / "negative_prompt_only.wav"),
    ]

    for label, prompt, path in baselines:
        if skip_existing and path.exists():
            rows.append({"kind": "prompt_only", "label": label, "alpha": "", "path": str(path)})
            continue

        print(f"  [prompt-only] {label}: {prompt!r}")
        z0_edit = forward_from_zT_with_prompt(
            editor.pipe,
            zT,
            prompt=prompt,
            cfg_scale=cfg_scale,
            steps=steps,
            max_new_tokens=max_new_tokens,
            lora_multiplier=0.0,
            show_progress=show_inner_progress,
        )
        wav_edit = decode_latents_to_audio(editor.pipe, z0_edit, wav_len=wav_len)
        save_wav(path, wav_edit, sr)
        rows.append({"kind": "prompt_only", "label": label, "alpha": "", "path": str(path)})

        del z0_edit, wav_edit
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Slider outputs: same target/edit-preserving prompt, alpha controls LoRA direction/strength.
    for i, alpha in enumerate(tqdm(alphas, desc=f"LoRA renders | {source_name}", leave=True)):
        alpha = float(alpha)
        out_path = lora_dir / f"alpha_{i:03d}_s{strength_tag(alpha)}.wav"

        if skip_existing and out_path.exists():
            rows.append({"kind": "lora_slider", "label": "slider", "alpha": alpha, "path": str(out_path)})
            continue

        z0_edit = forward_from_zT_with_prompt(
            editor.pipe,
            zT,
            prompt=prompt_target,
            cfg_scale=cfg_scale,
            steps=steps,
            max_new_tokens=max_new_tokens,
            lora_multiplier=alpha,
            show_progress=show_inner_progress,
        )
        wav_edit = decode_latents_to_audio(editor.pipe, z0_edit, wav_len=wav_len)
        save_wav(out_path, wav_edit, sr)
        rows.append({"kind": "lora_slider", "label": "slider", "alpha": alpha, "path": str(out_path)})

        del z0_edit, wav_edit
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metadata = {
        "source_audio": str(audio_path),
        "source_name": source_name,
        "sr": sr,
        "wav_len": wav_len,
        "prompt_target": prompt_target,
        "prompt_positive": prompt_positive,
        "prompt_negative": prompt_negative,
        "alphas": [float(x) for x in alphas],
        "outputs": rows,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Per-source CSV for easy bookkeeping.
    csv_path = source_dir / "outputs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["kind", "label", "alpha", "path"])
        writer.writeheader()
        writer.writerows(rows)

    del encoded, wav_orig, zT
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Batch render AudioLDM2 LoRA slider edits. "
            "For each selected input WAV, samples alpha values from Student-t(df=3, scale=3.2), "
            "renders LoRA slider outputs, plus positive/negative prompt-only baselines."
        )
    )

    p.add_argument("--model_path", required=True, help="Path to local AudioLDM2 model folder.")
    p.add_argument("--lora_checkpoint", required=True, help="Path to exported LoRA checkpoint.")
    p.add_argument("--input_folder", required=True, help="Folder containing original audio files.")
    p.add_argument("--output_folder", required=True, help="Where to save rendered outputs.")

    p.add_argument("--prompt_target", required=True, help="Edit-preserving prompt used with LoRA slider.")
    p.add_argument("--prompt_positive", required=True, help="Positive prompt-only baseline prompt.")
    p.add_argument("--prompt_negative", required=True, help="Negative prompt-only baseline prompt.")

    p.add_argument("--num_audios", type=int, default=10, help="Number of original sounds to edit.")
    p.add_argument("--num_alpha_samples", type=int, default=30, help="Number of LoRA alpha samples per input.")
    p.add_argument("--student_df", type=float, default=3.0, help="Student-t degrees of freedom.")
    p.add_argument("--student_scale", type=float, default=3.2, help="Scale multiplier for Student-t samples.")
    p.add_argument("--clip_alpha_abs", type=float, default=None, help="Optional absolute clipping of alpha values.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random_sample_audios", action="store_true", help="Randomly select input audio files instead of first sorted files.")

    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--target_audio_length_s", type=float, default=10.0)

    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--lora_target_keywords",
        nargs="+",
        default=["to_q", "to_k", "to_v", "to_out.0"],
        help="LoRA target keywords; must match training.",
    )
    p.add_argument("--no_strict_lora", action="store_true")

    p.add_argument("--save_original", action="store_true")
    p.add_argument("--no_skip_existing", action="store_true", help="Re-render files even if outputs already exist.")
    p.add_argument("--show_inner_progress", action="store_true", help="Show timestep-level denoising progress bars.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_folder = Path(args.input_folder)
    output_folder = Path(args.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    all_audio = list_audio_files(input_folder)
    if len(all_audio) == 0:
        raise RuntimeError(f"No audio files found in {input_folder}")

    selected_audio = sample_audio_paths(
        all_audio,
        n=int(args.num_audios),
        seed=int(args.seed),
        random_sample=bool(args.random_sample_audios),
    )

    alphas = sample_student_t_alphas(
        n=int(args.num_alpha_samples),
        df=float(args.student_df),
        scale=float(args.student_scale),
        seed=int(args.seed),
        clip_abs=args.clip_alpha_abs,
    )

    print("=" * 80)
    print("Batch LoRA slider rendering")
    print("=" * 80)
    print("model_path:       ", args.model_path)
    print("lora_checkpoint:  ", args.lora_checkpoint)
    print("input_folder:     ", input_folder)
    print("output_folder:    ", output_folder)
    print("num audio files:  ", len(selected_audio))
    print("num alphas/audio: ", len(alphas))
    print("alpha distribution: Student-t(df={}, scale={})".format(args.student_df, args.student_scale))
    print("alpha min/max:    ", float(np.min(alphas)), float(np.max(alphas)))
    print("steps/cfg:        ", args.steps, args.cfg_scale)
    print("lora rank/alpha:  ", args.lora_rank, args.lora_alpha)
    print("prompt_target:    ", repr(args.prompt_target))
    print("prompt_positive:  ", repr(args.prompt_positive))
    print("prompt_negative:  ", repr(args.prompt_negative))
    print("=" * 80)

    # Save global config and sampled alphas.
    global_meta = {
        "args": vars(args),
        "selected_audio": [str(p) for p in selected_audio],
        "alphas": [float(x) for x in alphas],
    }
    (output_folder / "run_metadata.json").write_text(json.dumps(global_meta, indent=2), encoding="utf-8")
    np.savetxt(output_folder / "sampled_alphas.txt", alphas, fmt="%.8f")

    print("\nLoading AudioLDM2 editor...")
    editor_cfg = EditorConfig(
        model_path=args.model_path,
        target_audio_length_s=float(args.target_audio_length_s),
        steps=int(args.steps),
        max_new_tokens=int(args.max_new_tokens),
    )
    editor = AudioLDM2Editor(editor_cfg)

    print("Injecting LoRA modules...")
    lora_cfg = LoRAConfig(
        rank=int(args.lora_rank),
        alpha=float(args.lora_alpha),
        dropout=float(args.lora_dropout),
        target_keywords=list(args.lora_target_keywords),
    )
    editor.inject_lora(lora_cfg, verbose=True)

    print("Loading LoRA checkpoint...")
    ckpt_info = load_exported_lora_checkpoint_into_unet(
        editor.pipe.unet,
        args.lora_checkpoint,
        strict=not args.no_strict_lora,
        verbose=True,
    )
    print("[LoRA stats]", lora_stats(editor.pipe.unet))

    (output_folder / "checkpoint_load_info.json").write_text(json.dumps({
        "num_loaded": ckpt_info["num_loaded"],
        "num_missing": len(ckpt_info["missing"]),
        "num_wrong_shape": len(ckpt_info["wrong_shape"]),
        "lora_stats": lora_stats(editor.pipe.unet),
    }, indent=2), encoding="utf-8")

    for audio_path in tqdm(selected_audio, desc="Input audios"):
        render_one_audio(
            editor=editor,
            audio_path=audio_path,
            out_dir=output_folder,
            alphas=alphas,
            prompt_target=args.prompt_target,
            prompt_positive=args.prompt_positive,
            prompt_negative=args.prompt_negative,
            steps=int(args.steps),
            cfg_scale=float(args.cfg_scale),
            max_new_tokens=int(args.max_new_tokens),
            save_original=bool(args.save_original),
            skip_existing=not args.no_skip_existing,
            show_inner_progress=bool(args.show_inner_progress),
        )

    print("\nDone.")
    print("Outputs saved to:", output_folder)


if __name__ == "__main__":
    main()
