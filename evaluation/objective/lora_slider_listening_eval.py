#!/usr/bin/env python
"""
Executable listening/evaluation renderer for an AudioLDM2 LoRA slider.

This is a script version of the original notebook, with all paths exposed as
arguments and with slider terminology renamed from piano/guitar to
positive/negative.

It loads one source audio, performs DDIM inversion once, renders LoRA slider
outputs for the requested strengths, and saves all WAV files plus metadata.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch


def parse_strengths(values: List[str]) -> List[float]:
    out: List[float] = []
    for v in values:
        for token in str(v).replace(",", " ").split():
            if token.strip():
                out.append(float(token))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render listening examples from a trained AudioLDM2 LoRA slider."
    )

    # Paths
    p.add_argument("--project_root", required=True, help="Path to audioldm2_slider_project root.")
    p.add_argument("--model_path", required=True, help="Local AudioLDM2 model path.")
    p.add_argument("--lora_checkpoint", required=True, help="Path to LoRA checkpoint .pt.")
    p.add_argument("--audio_path", required=True, help="Input audio file to edit.")
    p.add_argument("--output_dir", required=True, help="Directory where rendered WAVs and metadata are saved.")

    # Slider prompts. Internally, older trainer code may still call them piano/guitar;
    # this script exposes them as positive/negative.
    p.add_argument("--positive_prompt", required=True, help="Prompt corresponding to positive slider direction.")
    p.add_argument("--negative_prompt", required=True, help="Prompt corresponding to negative slider direction.")

    # LoRA config
    p.add_argument("--lora_rank", type=int, required=True)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--lora_target_keywords",
        nargs="+",
        default=["to_q", "to_k", "to_v", "to_out.0"],
        help="UNet linear module name keywords where LoRA was injected.",
    )

    # AudioLDM2 / inversion config
    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--invert_prompt", default="")
    p.add_argument("--device", default=None, help="cuda, cpu, mps, or leave empty for auto.")

    # Rendering
    p.add_argument(
        "--strengths",
        nargs="+",
        default=["-3", "-2.5", "-2", "-1", "1", "2", "3"],
        help="Slider strengths, e.g. --strengths -4 -2 -1 0 1 2 4",
    )
    p.add_argument(
        "--strength_mode",
        choices=["signed", "magnitude"],
        default="signed",
        help=(
            "signed: pass the signed strength as lora_multiplier, matching the notebook. "
            "magnitude: select positive/negative branch by sign and pass abs(strength)."
        ),
    )
    p.add_argument("--save_zero_outputs", action="store_true", help="Also render LoRA=0 positive/negative calls.")
    p.add_argument("--plot_envelopes", action="store_true", help="Save an RMS envelope comparison plot.")
    p.add_argument("--overwrite", action="store_true")

    # Checkpoint loading
    p.add_argument(
        "--checkpoint_format",
        choices=["auto", "exported_lora", "state_dict"],
        default="auto",
        help=(
            "exported_lora expects keys ending in .lora_A.weight/.lora_B.weight; "
            "state_dict loads directly into UNet with strict=False; auto tries exported first then state_dict."
        ),
    )
    p.add_argument("--strict_lora_load", action="store_true", help="Fail if exported LoRA keys do not load cleanly.")

    return p.parse_args()


def sanitize_float_for_filename(x: float) -> str:
    return f"{x:+.3f}".replace("+", "p").replace("-", "m").replace(".", "d")


def peak_normalize_np(wav: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > eps:
        return wav / peak
    return wav


def save_wav_compat(path: Path, wav: np.ndarray, sr: int) -> None:
    import soundfile as sf

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.squeeze(wav)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr)


def rms_envelope(wav: np.ndarray, frame: int = 1024, hop: int = 256) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    vals = []
    if len(wav) < frame:
        chunk = np.pad(wav, (0, frame - len(wav)))
        return np.array([np.sqrt(np.mean(chunk**2) + 1e-8)], dtype=np.float32)
    for i in range(0, max(1, len(wav) - frame + 1), hop):
        chunk = wav[i : i + frame]
        vals.append(np.sqrt(np.mean(chunk**2) + 1e-8))
    return np.asarray(vals, dtype=np.float32)


def save_envelope_plot(reference_wav, rendered: List[dict], sr: int, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    ref_env = rms_envelope(reference_wav)
    t_ref = np.arange(len(ref_env)) * 256 / sr

    plt.figure(figsize=(12, 4))
    plt.plot(t_ref, ref_env, label="original", linewidth=2)

    for item in rendered:
        env = rms_envelope(item["wav"])
        t = np.arange(len(env)) * 256 / sr
        plt.plot(t, env, label=item["label"], alpha=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("RMS envelope")
    plt.title("Temporal envelope comparison")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close()


def instantiate_trainer_config(TrainerConfig, **kwargs):
    """Create TrainerConfig while tolerating slightly different field names across project versions."""
    sig = inspect.signature(TrainerConfig)
    accepted = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return TrainerConfig(**filtered)


def load_exported_lora_checkpoint_into_unet(unet, LoRALinear, checkpoint_path: Path, strict: bool, verbose: bool = True) -> Dict:
    state = torch.load(checkpoint_path, map_location="cpu")

    num_loaded = 0
    missing = []
    wrong_shape = []
    ignored = []

    modules = dict(unet.named_modules())

    for key, value in state.items():
        if key.endswith(".lora_A.weight"):
            module_name = key[: -len(".lora_A.weight")]
            sub_name = "lora_A"
        elif key.endswith(".lora_B.weight"):
            module_name = key[: -len(".lora_B.weight")]
            sub_name = "lora_B"
        else:
            ignored.append(key)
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
        print(f"Loaded {num_loaded} exported LoRA tensors from {checkpoint_path}")
        if missing:
            print(f"[WARN] Missing exported-LoRA targets for {len(missing)} keys")
            for x in missing[:10]:
                print("  ", x)
        if wrong_shape:
            print(f"[WARN] Shape mismatches for {len(wrong_shape)} keys")
            for x in wrong_shape[:10]:
                print("  ", x)
        if ignored:
            print(f"Ignored {len(ignored)} non-exported-LoRA keys")

    if strict and (missing or wrong_shape):
        raise RuntimeError("Exported LoRA checkpoint did not load cleanly.")

    return {
        "format": "exported_lora",
        "num_loaded": num_loaded,
        "missing": missing,
        "wrong_shape": wrong_shape,
        "ignored": ignored,
    }


def load_unet_state_dict(unet, checkpoint_path: Path) -> Dict:
    state = torch.load(checkpoint_path, map_location="cpu")
    missing, unexpected = unet.load_state_dict(state, strict=False)
    print(f"Loaded UNet state dict with strict=False: missing={len(missing)}, unexpected={len(unexpected)}")
    return {
        "format": "state_dict",
        "num_tensors": len(state),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }


def count_lora_parameters(model) -> Tuple[int, int]:
    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            n = param.numel()
            total_params += n
            if param.requires_grad:
                trainable_params += n
    return total_params, trainable_params


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
    from audioldm2_slider.trainer import LoRASliderTrainer, TrainerConfig
    from audioldm2_slider.lora import LoRAConfig, LoRALinear
    from audioldm2_slider.utils import decode_latents_to_audio

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    strengths = parse_strengths(args.strengths)
    audio_path = Path(args.audio_path)
    lora_checkpoint = Path(args.lora_checkpoint)

    config = vars(args).copy()
    config["strengths_resolved"] = strengths
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("Loading editor...")
    editor_cfg = EditorConfig(
        model_path=args.model_path,
        device=args.device,
        target_audio_length_s=args.target_audio_length_s,
        steps=args.steps,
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
    editor.inject_lora(lora_cfg)

    print("Loading LoRA checkpoint...")
    load_info = None
    if args.checkpoint_format in ("auto", "exported_lora"):
        load_info = load_exported_lora_checkpoint_into_unet(
            editor.pipe.unet,
            LoRALinear,
            lora_checkpoint,
            strict=args.strict_lora_load,
            verbose=True,
        )
        if args.checkpoint_format == "auto" and load_info["num_loaded"] == 0:
            print("No exported LoRA tensors loaded; falling back to UNet state_dict loading.")
            load_info = load_unet_state_dict(editor.pipe.unet, lora_checkpoint)
    elif args.checkpoint_format == "state_dict":
        load_info = load_unet_state_dict(editor.pipe.unet, lora_checkpoint)

    total_lora, trainable_lora = count_lora_parameters(editor.pipe.unet)
    total_model = sum(p.numel() for p in editor.pipe.unet.parameters())
    print(f"LoRA parameters total: {total_lora:,}")
    print(f"LoRA parameters trainable: {trainable_lora:,}")
    print(f"Total UNet parameters: {total_model:,}")
    if total_model:
        print(f"LoRA percentage: {100 * total_lora / total_model:.4f}%")

    trainer_cfg = instantiate_trainer_config(
        TrainerConfig,
        training_regime="prompt_free_paired",
        # Older project code may still use prompt_piano/prompt_guitar internally.
        # We map them here to positive/negative labels at the script boundary.
        prompt_piano=args.positive_prompt,
        prompt_guitar=args.negative_prompt,
        prompt_positive=args.positive_prompt,
        prompt_negative=args.negative_prompt,
        train_audio_length_s=args.target_audio_length_s,
        train_cfg_scale=args.cfg_scale,
        train_steps=args.steps,
        train_max_new_tokens=args.max_new_tokens,
        num_epochs=1,
        dataset_root="",
        train_songs=[],
        val_songs=[],
        out_dir=str(output_dir),
    )
    trainer = LoRASliderTrainer(editor, trainer_cfg)

    # Evaluation only.
    torch.set_grad_enabled(False)
    for module in [
        editor.pipe.unet,
        editor.pipe.vae,
        editor.pipe.text_encoder,
        editor.pipe.text_encoder_2,
        editor.pipe.projection_model,
        editor.pipe.language_model,
    ]:
        try:
            module.eval()
            module.requires_grad_(False)
        except Exception:
            pass

    print("Encoding and inverting source audio...")
    with torch.inference_mode():
        encoded = editor.encode_and_invert_audio(str(audio_path), invert_prompt=args.invert_prompt)
    wav_orig = encoded["wav"]
    sr = int(encoded["sr"])
    zT = encoded["zT"].to(editor.pipe.device, dtype=torch.float32)
    wav_len = int(encoded["wav_len"])

    print("Audio encoded and inverted.")
    print("wav_len:", wav_len, "| sr:", sr)
    print("editor.device:", editor.device)
    print("UNet device:", next(editor.pipe.unet.parameters()).device)

    metadata_rows: List[Dict] = []

    orig_path = renders_dir / "original.wav"
    if args.overwrite or not orig_path.exists():
        save_wav_compat(orig_path, peak_normalize_np(wav_orig), sr)
    metadata_rows.append({
        "kind": "original",
        "strength": 0.0,
        "direction": 0,
        "side": "original",
        "path": str(orig_path),
    })

    @torch.no_grad()
    def render_with_lora(direction: int, lora_strength: float) -> np.ndarray:
        editor.pipe.unet.eval()
        z0_edit = trainer.forward_edit_latent(
            zT,
            direction=direction,
            lora_multiplier=float(lora_strength),
        )
        wav_edit = decode_latents_to_audio(editor.pipe, z0_edit, wav_len=wav_len)
        return np.asarray(wav_edit, dtype=np.float32)

    rendered_for_plot: List[Dict] = []

    if args.save_zero_outputs:
        for direction, side in [(+1, "positive"), (-1, "negative")]:
            out_path = renders_dir / f"slider_zero_{side}.wav"
            if args.overwrite or not out_path.exists():
                wav_zero = render_with_lora(direction=direction, lora_strength=0.0)
                save_wav_compat(out_path, peak_normalize_np(wav_zero), sr)
            metadata_rows.append({
                "kind": "zero",
                "strength": 0.0,
                "direction": direction,
                "side": side,
                "path": str(out_path),
            })

    for s in strengths:
        direction = +1 if s >= 0 else -1
        lora_multiplier = float(s) if args.strength_mode == "signed" else abs(float(s))
        side = "positive" if direction == +1 else "negative"
        tag = sanitize_float_for_filename(float(s))
        out_path = renders_dir / f"slider_{tag}_{side}.wav"

        if args.overwrite or not out_path.exists():
            wav_edit = render_with_lora(direction=direction, lora_strength=lora_multiplier)
            save_wav_compat(out_path, peak_normalize_np(wav_edit), sr)
        else:
            # Load only if needed for envelope plotting.
            wav_edit = None

        metadata_rows.append({
            "kind": "slider",
            "strength": float(s),
            "direction": direction,
            "side": side,
            "lora_multiplier": lora_multiplier,
            "path": str(out_path),
        })
        print(f"Rendered strength {s:+.3f} -> {out_path}")

        if args.plot_envelopes:
            if wav_edit is None:
                import soundfile as sf
                wav_edit, _ = sf.read(str(out_path), always_2d=False)
            rendered_for_plot.append({"wav": wav_edit, "label": f"{s:+.1f}"})

    metadata_path = output_dir / "render_manifest.csv"
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in metadata_rows for k in row.keys()}))
        writer.writeheader()
        writer.writerows(metadata_rows)

    if args.plot_envelopes:
        save_envelope_plot(wav_orig, rendered_for_plot, sr, output_dir / "rms_envelope_comparison.png")

    with open(output_dir / "load_info.json", "w", encoding="utf-8") as f:
        # Convert non-serializable tuples etc.
        json.dump(json.loads(json.dumps(load_info, default=str)), f, indent=2)

    print("Done.")
    print("Rendered WAVs:", renders_dir)
    print("Manifest:", metadata_path)


if __name__ == "__main__":
    main()
