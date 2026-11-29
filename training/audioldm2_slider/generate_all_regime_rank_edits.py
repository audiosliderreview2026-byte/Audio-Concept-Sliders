#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import re
from pathlib import Path

import numpy as np
import torch

from audioldm2_slider import (
    EditorConfig,
    AudioLDM2Editor,
    LoRAConfig,
    TrainerConfig,
    LoRASliderTrainer,
)
from audioldm2_slider.utils import decode_latents_to_audio, save_wav


REGIMES = {
    "paired_one_slider": False,
    "unpaired_one_slider": False,
    "paired_two_sliders": True,
    "unpaired_two_sliders": True,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate one training regime/rank on all WAVs using 30 Student-t slider values."
    )
    p.add_argument("--model_path", required=True)
    p.add_argument("--experiments_root", required=True)
    p.add_argument("--regime", choices=sorted(REGIMES), required=True)
    p.add_argument("--rank", type=int, choices=[8, 16, 32], required=True)
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_root", required=True)

    p.add_argument("--num_edits_per_sound", type=int, default=30)
    p.add_argument("--student_df", type=float, default=3.0)
    p.add_argument("--student_scale", type=float, default=5.0)
    p.add_argument("--student_center", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=46)

    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--audio_length_s", type=float, default=10.0)
    p.add_argument("--invert_prompt", default="footsteps")

    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def latest_lora_checkpoint(folder: Path) -> Path:
    """Pick the highest numbered lora_epoch_XXX.pt, falling back to lora_best.pt."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {folder}")

    candidates = []
    for p in folder.glob("lora_epoch_*.pt"):
        m = re.fullmatch(r"lora_epoch_(\d+)\.pt", p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    if candidates:
        return max(candidates, key=lambda x: x[0])[1]

    best = folder / "lora_best.pt"
    if best.is_file():
        return best

    # Allow an extra output directory level, but keep discovery deterministic.
    recursive = []
    for p in folder.glob("**/lora_epoch_*.pt"):
        m = re.fullmatch(r"lora_epoch_(\d+)\.pt", p.name)
        if m:
            recursive.append((int(m.group(1)), p))
    if recursive:
        return max(recursive, key=lambda x: x[0])[1]

    raise FileNotFoundError(f"No lora_epoch_*.pt or lora_best.pt found under {folder}")


def resolve_checkpoints(experiments_root: Path, regime: str, rank: int):
    """
    Expected layout:
      experiments_root/<regime>/rank8/...
      experiments_root/<regime>/rank16/...
      experiments_root/<regime>/rank32/...

    For two-slider regimes:
      rankN/tranquil_neutral/...
      rankN/neutral_maniacal/...
    """
    rank_dir = experiments_root / regime / f"rank{rank}"
    if REGIMES[regime]:
        tn = latest_lora_checkpoint(rank_dir / "tranquil_neutral")
        nm = latest_lora_checkpoint(rank_dir / "neutral_maniacal")
        return {"negative": tn, "positive": nm}
    return {"single": latest_lora_checkpoint(rank_dir)}


def extract_lora_state(checkpoint_path: Path):
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and state.get("format") == "audioldm2_lora_training_state_v1":
        state = state["lora_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {checkpoint_path}")
    return {k: v for k, v in state.items() if "lora_A" in k or "lora_B" in k}


def load_lora_state(unet, checkpoint_path: Path):
    state = extract_lora_state(checkpoint_path)
    params = dict(unet.named_parameters())
    loaded = 0
    mismatches = []
    for name, tensor in state.items():
        if name not in params:
            continue
        if tuple(params[name].shape) != tuple(tensor.shape):
            mismatches.append((name, tuple(tensor.shape), tuple(params[name].shape)))
            continue
        params[name].data.copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
        loaded += 1
    if mismatches:
        msg = "\n".join(f"{n}: ckpt={a}, model={b}" for n, a, b in mismatches)
        raise RuntimeError("LoRA shape mismatch:\n" + msg)
    if loaded == 0:
        raise RuntimeError(f"No LoRA tensors loaded from {checkpoint_path}")
    print(f"[LoRA] loaded {loaded} tensors from {checkpoint_path}", flush=True)


def sample_alphas(n, df, scale, center, seed):
    rng = np.random.default_rng(seed)
    return (center + scale * rng.standard_t(df=df, size=n)).astype(np.float64)


def alpha_tag(alpha):
    return ("p" if alpha >= 0 else "m") + f"{abs(alpha):.6f}".replace(".", "p")


@torch.no_grad()
def reverse_from_zT(trainer, zT, prompt, multiplier):
    branch = trainer._encode_branch(prompt)
    x = zT.clone()
    for t in trainer.timesteps:
        eps = trainer._compute_eps_from_branch(
            x, t, branch,
            lora_multiplier=float(multiplier),
            cfg_scale=trainer.config.train_cfg_scale,
        )
        x = trainer.pipe.scheduler.step(
            eps, t, x, **trainer.extra_step_kwargs
        ).prev_sample
    return x


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    experiments_root = Path(args.experiments_root)
    output_dir = Path(args.output_root) / args.regime / f"rank{args.rank}"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = resolve_checkpoints(experiments_root, args.regime, args.rank)
    print(f"[CONFIG] regime={args.regime} rank={args.rank}", flush=True)
    for side, ckpt in checkpoints.items():
        print(f"[CHECKPOINT] {side}: {ckpt}", flush=True)
    print(f"[OUTPUT] {output_dir}", flush=True)

    wavs = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"],
        key=lambda p: p.name.lower(),
    )
    if not wavs:
        raise RuntimeError(f"No WAV files in {input_dir}")

    # One AudioLDM2 instance per array task/regime/rank.
    editor = AudioLDM2Editor(EditorConfig(
        model_path=args.model_path,
        target_audio_length_s=args.audio_length_s,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
    ))
    editor.inject_lora(
        LoRAConfig(rank=args.rank, alpha=args.lora_alpha, dropout=args.lora_dropout),
        verbose=True,
    )
    editor.pipe.unet.to(editor.pipe.device, dtype=torch.float32)
    editor.pipe.unet.eval()

    trainer = LoRASliderTrainer(
        editor,
        TrainerConfig(
            training_regime="prompt",
            prompt_target="",
            prompt_neutral=args.invert_prompt,
            prompt_positive="maniacal footsteps",
            prompt_negative="tranquil footsteps",
            train_audio_length_s=args.audio_length_s,
            train_cfg_scale=args.cfg_scale,
            train_steps=args.steps,
            train_max_new_tokens=args.max_new_tokens,
            num_epochs=1,
        ),
    )

    # Single slider stays loaded. For dual sliders we cache both states on CPU
    # and swap the LoRA weights according to the sign of the requested alpha.
    if "single" in checkpoints:
        load_lora_state(editor.pipe.unet, checkpoints["single"])
        states = None
    else:
        states = {
            "negative": extract_lora_state(checkpoints["negative"]),
            "positive": extract_lora_state(checkpoints["positive"]),
        }
        active_side = None

    manifest = []

    for source_index, audio_path in enumerate(wavs):
        # Same source-specific Student-t convention as before.
        alphas = sample_alphas(
            args.num_edits_per_sound,
            args.student_df,
            args.student_scale,
            args.student_center,
            args.seed + source_index,
        )

        print(f"\n[{source_index+1}/{len(wavs)}] {audio_path.name}", flush=True)
        print(f"  alpha min/max: {alphas.min():+.4f} / {alphas.max():+.4f}", flush=True)

        # IMPORTANT: LoRA must have zero multiplier during inversion.
        with torch.inference_mode():
            encoded = editor.encode_and_invert_audio(
                str(audio_path), invert_prompt=args.invert_prompt
            )
        zT = encoded["zT"].detach().to(editor.pipe.device, dtype=torch.float32)
        sr = int(encoded["sr"])
        wav_len = int(encoded["wav_len"])
        del encoded

        # Group by sign for dual sliders to avoid reloading LoRA weights for
        # every single edit. Filenames retain the original sampled edit index.
        indexed = list(enumerate(alphas))
        if states is not None:
            indexed.sort(key=lambda ia: ia[1] >= 0)

        active_side = None
        for edit_index, alpha_np in indexed:
            alpha = float(alpha_np)
            if states is not None:
                side = "negative" if alpha < 0 else "positive"
                if side != active_side:
                    # Copy the selected independent slider into the injected
                    # rank-r LoRA modules. The sign is kept:
                    #   alpha < 0 -> tranquil side of tranquil<->neutral LoRA
                    #   alpha > 0 -> maniacal side of neutral<->maniacal LoRA
                    params = dict(editor.pipe.unet.named_parameters())
                    for name, tensor in states[side].items():
                        if name in params:
                            params[name].data.copy_(
                                tensor.to(params[name].device, dtype=params[name].dtype)
                            )
                    active_side = side
                    print(f"  switched dual slider -> {side}", flush=True)

            name = (
                f"{audio_path.stem}__edit_{edit_index:02d}"
                f"__alpha_{alpha_tag(alpha)}.wav"
            )
            dst = output_dir / name
            if dst.exists() and not args.overwrite:
                status = "existing"
            else:
                with torch.inference_mode():
                    z0_edit = reverse_from_zT(
                        trainer, zT, args.invert_prompt, alpha
                    )
                    wav_edit = decode_latents_to_audio(
                        editor.pipe, z0_edit, wav_len=wav_len
                    )
                save_wav(dst, wav_edit, sr)
                del z0_edit, wav_edit
                status = "generated"

            manifest.append({
                "source_file": audio_path.name,
                "source_index": source_index,
                "source_seed": args.seed + source_index,
                "edit_index": edit_index,
                "alpha": alpha,
                "regime": args.regime,
                "rank": args.rank,
                "checkpoint": str(
                    checkpoints["single"] if "single" in checkpoints
                    else checkpoints["negative" if alpha < 0 else "positive"]
                ),
                "output_file": name,
                "status": status,
            })

        del zT
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nDone: {len(wavs)} inputs x {args.num_edits_per_sound} = {len(manifest)} WAVs")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
