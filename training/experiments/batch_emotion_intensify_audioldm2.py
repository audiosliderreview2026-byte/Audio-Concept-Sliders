#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import traceback
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import soundfile as sf
import torch

from audioldm2_slider.diffusion import predict_eps_cfg
from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
from audioldm2_slider.utils import decode_latents_to_audio


SCRIPT_VERSION = "2026-05-28-device-audit-v4-paste"


DEFAULT_ANGRY_PROMPT = (
    "an extremely angry, aggressive, furious, violent, explosive footstep sound; "
    "hard stomping, heavy force, sharp transient attacks, tense rhythm, high arousal, "
    "low valence, hostile and forceful walking; close dry Foley footsteps, no speech, no music"
)

DEFAULT_CALM_PROMPT = (
    "an extremely calm, peaceful, gentle, relaxed, soothing footstep sound; "
    "soft light steps, smooth rounded attacks, slow steady rhythm, low arousal, "
    "positive valence, tranquil and unthreatening walking; close dry Foley footsteps, no speech, no music"
)

DEFAULT_NEGATIVE_PROMPT = (
    "speech, voice, talking, music, melody, singing, crowd, traffic, wind, rain, reverb, echo, "
    "distorted audio, clipping, noisy recording, unrelated sounds, animal sounds"
)

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--angry_dir", type=Path, required=True)
    p.add_argument("--calm_dir", type=Path, required=True)
    p.add_argument("--output_root", type=Path, required=True)

    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--editor_config_json", type=Path, default=None)

    p.add_argument("--train_steps", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])

    p.add_argument("--angry_prompt", type=str, default=DEFAULT_ANGRY_PROMPT)
    p.add_argument("--calm_prompt", type=str, default=DEFAULT_CALM_PROMPT)
    p.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    p.add_argument("--invert_prompt", type=str, default="")

    p.add_argument("--angry_suffix", type=str, default="angry2")
    p.add_argument("--calm_suffix", type=str, default="calm2")
    p.add_argument("--angry_out_name", type=str, default="angry2")
    p.add_argument("--calm_out_name", type=str, default="calm2")

    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug_devices", action="store_true")
    return p.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def list_audio_files(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted([p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in AUDIO_EXTS])


def safe_audio_array(wav) -> np.ndarray:
    if torch.is_tensor(wav):
        wav = wav.detach().cpu().float().numpy()
    wav = np.asarray(wav, dtype=np.float32)
    wav = np.squeeze(wav)

    if wav.ndim > 1:
        if wav.shape[0] <= 8:
            wav = wav.mean(axis=0)
        elif wav.shape[-1] <= 8:
            wav = wav.mean(axis=-1)
        else:
            wav = wav.reshape(-1)

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav.astype(np.float32)


def build_editor_config(args: argparse.Namespace) -> EditorConfig:
    cfg_kwargs = {}

    if args.editor_config_json is not None:
        with open(args.editor_config_json, "r", encoding="utf-8") as f:
            cfg_kwargs.update(json.load(f))

    if args.model_path is not None:
        cfg_kwargs.setdefault("model_path", args.model_path)

    try:
        sig = inspect.signature(EditorConfig)
        valid = set(sig.parameters.keys())
        cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid}
    except Exception:
        pass

    return EditorConfig(**cfg_kwargs)


def move_obj_to_device(obj: Any, device: torch.device, dtype: torch.dtype, seen: set[int]) -> Any:
    oid = id(obj)
    if oid in seen:
        return obj
    seen.add(oid)

    if isinstance(obj, torch.nn.Module):
        obj.to(device=device, dtype=dtype)
        obj.eval()
        return obj

    if torch.is_tensor(obj):
        if obj.dtype.is_floating_point:
            return obj.to(device=device, dtype=dtype)
        return obj.to(device=device)

    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            obj[k] = move_obj_to_device(v, device, dtype, seen)
        return obj

    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = move_obj_to_device(v, device, dtype, seen)
        return obj

    if isinstance(obj, tuple):
        return tuple(move_obj_to_device(v, device, dtype, seen) for v in obj)

    return obj


def move_pipe_everything_to_device(pipe, device: torch.device, dtype: torch.dtype) -> None:
    """
    More aggressive than pipe.to(device). This catches extra AudioLDM2 components,
    including vocoder/projection/language modules if they are stored outside
    the usual diffusers component list.
    """
    pipe.to(device)

    seen: set[int] = set()

    # Official diffusers components.
    if hasattr(pipe, "components"):
        for name, comp in pipe.components.items():
            new_comp = move_obj_to_device(comp, device, dtype, seen)
            try:
                setattr(pipe, name, new_comp)
            except Exception:
                pass

    # Any direct attribute that is a torch module/tensor/container.
    for name, value in list(vars(pipe).items()):
        if name.startswith("_"):
            continue
        if isinstance(value, (torch.nn.Module, torch.Tensor, dict, list, tuple)):
            try:
                new_value = move_obj_to_device(value, device, dtype, seen)
                setattr(pipe, name, new_value)
            except Exception:
                pass

    # Scheduler can hold tensor buffers.
    if hasattr(pipe, "scheduler"):
        for name, value in list(vars(pipe.scheduler).items()):
            if torch.is_tensor(value):
                try:
                    setattr(pipe.scheduler, name, value.to(device))
                except Exception:
                    pass


def first_param_device(module: torch.nn.Module) -> str:
    for p in module.parameters(recurse=True):
        return f"{p.device}/{p.dtype}"
    for b in module.buffers(recurse=True):
        return f"{b.device}/{b.dtype}"
    return "no parameters"


def audit_devices(editor: AudioLDM2Editor, label: str) -> None:
    print(f"[DEVICE AUDIT] {label}", flush=True)
    print(f"  editor.device = {getattr(editor, 'device', None)}", flush=True)

    pipe = editor.pipe
    names = []
    if hasattr(pipe, "components"):
        names.extend(list(pipe.components.keys()))

    names.extend([
        "unet",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "projection_model",
        "language_model",
        "vocoder",
        "mel_spectrogram",
        "feature_extractor",
    ])

    for name in sorted(set(names)):
        obj = getattr(pipe, name, None)
        if isinstance(obj, torch.nn.Module):
            print(f"  pipe.{name}: {first_param_device(obj)}", flush=True)

    sched = getattr(pipe, "scheduler", None)
    if sched is not None:
        for k, v in vars(sched).items():
            if torch.is_tensor(v):
                print(f"  scheduler.{k}: {v.device}/{v.dtype}", flush=True)


def recursive_to_device(x: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if torch.is_tensor(x):
        if x.dtype.is_floating_point:
            return x.to(device=device, dtype=dtype)
        return x.to(device=device)

    if isinstance(x, tuple):
        return tuple(recursive_to_device(v, device, dtype) for v in x)

    if isinstance(x, list):
        return [recursive_to_device(v, device, dtype) for v in x]

    if isinstance(x, dict):
        return {k: recursive_to_device(v, device, dtype) for k, v in x.items()}

    return x


def prepare_editor(args: argparse.Namespace) -> tuple[AudioLDM2Editor, torch.device, torch.dtype]:
    device = torch.device(args.device)
    dtype = torch_dtype(args.dtype)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    cfg = build_editor_config(args)
    editor = AudioLDM2Editor(cfg)

    editor.device = str(device)
    move_pipe_everything_to_device(editor.pipe, device, dtype)
    editor.pipe.scheduler.set_timesteps(args.train_steps, device=device)

    # Important: some custom editors keep a separate .device or cached tensors.
    editor.device = str(device)

    return editor, device, dtype


@torch.no_grad()
def forward_edit(
    editor: AudioLDM2Editor,
    zT: torch.Tensor,
    branch: Tuple,
    timesteps: torch.Tensor,
    extra_step_kwargs: dict,
    cfg_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    pt, am, gt, pu, amu, gu = branch
    x = zT.clone().to(device=device, dtype=dtype)

    for i in range(len(timesteps) - 1):
        t = timesteps[i].to(device)

        eps = predict_eps_cfg(
            editor.pipe,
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

        if torch.is_tensor(eps):
            eps = eps.to(device=device, dtype=dtype)

        x = editor.pipe.scheduler.step(eps, t, x, **extra_step_kwargs).prev_sample
        x = x.to(device=device, dtype=dtype)

    return x


def output_path_for(in_path: Path, in_root: Path, out_root: Path, suffix: str, recursive: bool) -> Path:
    rel = in_path.relative_to(in_root) if recursive else Path(in_path.name)
    return out_root / rel.parent / f"{rel.stem}_{suffix}.wav"


def edit_folder(
    editor: AudioLDM2Editor,
    args: argparse.Namespace,
    in_dir: Path,
    out_dir: Path,
    suffix: str,
    target_prompt: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    files = list_audio_files(in_dir, args.recursive)
    if args.limit and args.limit > 0:
        files = files[: args.limit]

    if not files:
        print(f"[WARN] No audio files found in {in_dir}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Encoding prompt for {out_dir.name}", flush=True)

    # Re-move before encode_prompt, in case editor init or previous calls moved something.
    move_pipe_everything_to_device(editor.pipe, device, dtype)
    editor.pipe.scheduler.set_timesteps(args.train_steps, device=device)

    branch = editor.encode_prompt(target_prompt, args.negative_prompt)
    branch = recursive_to_device(branch, device, dtype)

    timesteps = editor.pipe.scheduler.timesteps.to(device)
    extra_step_kwargs = editor.pipe.prepare_extra_step_kwargs(generator=None, eta=args.eta)
    extra_step_kwargs = recursive_to_device(extra_step_kwargs, device, dtype)

    print(f"[INFO] Editing {len(files)} files from {in_dir} -> {out_dir}", flush=True)
    print(f"[INFO] Target prompt: {target_prompt}", flush=True)
    print(f"[INFO] Negative prompt: {args.negative_prompt}", flush=True)

    for idx, audio_path in enumerate(files, start=1):
        out_path = output_path_for(audio_path, in_dir, out_dir, suffix, args.recursive)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(files)}] skip existing: {out_path}", flush=True)
            continue

        try:
            print(f"[{idx}/{len(files)}] {audio_path.name} -> {out_path.name}", flush=True)

            # Re-move before every file: ugly but robust against custom methods
            # that may create CPU buffers internally.
            move_pipe_everything_to_device(editor.pipe, device, dtype)
            editor.pipe.scheduler.set_timesteps(args.train_steps, device=device)

            encoded = editor.encode_and_invert_audio(str(audio_path), invert_prompt=args.invert_prompt)
            
            move_pipe_everything_to_device(editor.pipe, device, dtype)
            editor.pipe.scheduler.set_timesteps(args.train_steps, device=device)
            timesteps = editor.pipe.scheduler.timesteps.to(device)
            
            zT = encoded["zT"].to(device=device, dtype=dtype)
            wav_len = encoded["wav_len"]
            sr = int(encoded.get("sr", 16000))

            z_edit = forward_edit(
                editor=editor,
                zT=zT,
                branch=branch,
                timesteps=timesteps,
                extra_step_kwargs=extra_step_kwargs,
                cfg_scale=args.cfg_scale,
                device=device,
                dtype=dtype,
            )

            # Decode can use vocoder/projection modules, so re-move again.
            move_pipe_everything_to_device(editor.pipe, device, dtype)
            wav = decode_latents_to_audio(editor.pipe, z_edit, wav_len=wav_len)

            wav_np = safe_audio_array(wav)
            sf.write(str(out_path), wav_np, sr)

            del encoded, zT, z_edit, wav, wav_np

            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        except Exception:
            print(f"[ERROR] Failed on {audio_path}", flush=True)
            traceback.print_exc()

            if args.debug_devices:
                audit_devices(editor, "after failure")

            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()


def main() -> None:
    print(f"[START] batch_emotion_intensify_audioldm2.py SCRIPT_VERSION={SCRIPT_VERSION}", flush=True)

    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.angry_dir.is_dir():
        raise FileNotFoundError(f"angry_dir does not exist: {args.angry_dir}")
    if not args.calm_dir.is_dir():
        raise FileNotFoundError(f"calm_dir does not exist: {args.calm_dir}")

    editor, device, dtype = prepare_editor(args)

    if args.debug_devices:
        audit_devices(editor, "after prepare_editor")

    angry_out = args.output_root / args.angry_out_name
    calm_out = args.output_root / args.calm_out_name

    edit_folder(
        editor=editor,
        args=args,
        in_dir=args.angry_dir,
        out_dir=angry_out,
        suffix=args.angry_suffix,
        target_prompt=args.angry_prompt,
        device=device,
        dtype=dtype,
    )

    edit_folder(
        editor=editor,
        args=args,
        in_dir=args.calm_dir,
        out_dir=calm_out,
        suffix=args.calm_suffix,
        target_prompt=args.calm_prompt,
        device=device,
        dtype=dtype,
    )

    print("[DONE]", flush=True)
    print(f"Angry outputs: {angry_out}", flush=True)
    print(f"Calm outputs:  {calm_out}", flush=True)


if __name__ == "__main__":
    main()