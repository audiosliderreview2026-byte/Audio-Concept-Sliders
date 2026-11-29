#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import inspect
import json
import shutil
import traceback
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import soundfile as sf
import torch

from audioldm2_slider.diffusion import predict_eps_cfg
from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
from audioldm2_slider.utils import decode_latents_to_audio


SCRIPT_VERSION = "2026-09-23-tranquil-maniacal-v1"


# ---------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------

EDIT_PROMPTS = {
    "tranquil": "tranquil footsteps",
    "maniacal": "maniacal footsteps",
}

DEFAULT_NEGATIVE_PROMPT = (
    "speech, voice, talking, music, melody, singing, crowd, traffic, "
    "wind, rain, reverb, echo, distorted audio, clipping, noisy recording, "
    "unrelated sounds, animal sounds"
)

AUDIO_EXTS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aiff",
    ".aif",
}


# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Folder containing source audio files.",
    )

    p.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Single folder receiving neutral, tranquil and maniacal WAVs.",
    )

    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--editor_config_json", type=Path, default=None)

    p.add_argument("--train_steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--eta", type=float, default=0.0)

    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )

    p.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
    )

    p.add_argument(
        "--negative_prompt",
        type=str,
        default=DEFAULT_NEGATIVE_PROMPT,
    )

    p.add_argument(
        "--invert_prompt",
        type=str,
        default="footsteps",
    )

    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug_devices", action="store_true")

    # SLURM array sharding
    p.add_argument(
        "--num_shards",
        type=int,
        default=1,
    )

    p.add_argument(
        "--shard_index",
        type=int,
        default=0,
    )

    return p.parse_args()


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def list_audio_files(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"

    return sorted(
        p
        for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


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


# ---------------------------------------------------------------------
# Editor setup
# ---------------------------------------------------------------------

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

        cfg_kwargs = {
            k: v
            for k, v in cfg_kwargs.items()
            if k in valid
        }
    except Exception:
        pass

    return EditorConfig(**cfg_kwargs)


def move_obj_to_device(
    obj: Any,
    device: torch.device,
    dtype: torch.dtype,
    seen: set[int],
) -> Any:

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
            obj[k] = move_obj_to_device(
                v, device, dtype, seen
            )
        return obj

    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = move_obj_to_device(
                v, device, dtype, seen
            )
        return obj

    if isinstance(obj, tuple):
        return tuple(
            move_obj_to_device(v, device, dtype, seen)
            for v in obj
        )

    return obj


def move_pipe_everything_to_device(
    pipe,
    device: torch.device,
    dtype: torch.dtype,
) -> None:

    pipe.to(device)

    seen: set[int] = set()

    if hasattr(pipe, "components"):
        for name, comp in pipe.components.items():
            new_comp = move_obj_to_device(
                comp, device, dtype, seen
            )

            try:
                setattr(pipe, name, new_comp)
            except Exception:
                pass

    for name, value in list(vars(pipe).items()):
        if name.startswith("_"):
            continue

        if isinstance(
            value,
            (
                torch.nn.Module,
                torch.Tensor,
                dict,
                list,
                tuple,
            ),
        ):
            try:
                new_value = move_obj_to_device(
                    value, device, dtype, seen
                )
                setattr(pipe, name, new_value)
            except Exception:
                pass

    if hasattr(pipe, "scheduler"):
        for name, value in list(vars(pipe.scheduler).items()):
            if torch.is_tensor(value):
                try:
                    setattr(
                        pipe.scheduler,
                        name,
                        value.to(device),
                    )
                except Exception:
                    pass


def recursive_to_device(
    x: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:

    if torch.is_tensor(x):
        if x.dtype.is_floating_point:
            return x.to(device=device, dtype=dtype)
        return x.to(device=device)

    if isinstance(x, tuple):
        return tuple(
            recursive_to_device(v, device, dtype)
            for v in x
        )

    if isinstance(x, list):
        return [
            recursive_to_device(v, device, dtype)
            for v in x
        ]

    if isinstance(x, dict):
        return {
            k: recursive_to_device(v, device, dtype)
            for k, v in x.items()
        }

    return x


def prepare_editor(
    args: argparse.Namespace,
) -> tuple[AudioLDM2Editor, torch.device, torch.dtype]:

    # Device
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    elif args.device == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            print(
                "[WARN] CUDA requested but unavailable. "
                "Falling back to CPU.",
                flush=True,
            )
            device = torch.device("cpu")

    else:
        device = torch.device("cpu")

    # dtype
    dtype = torch_dtype(args.dtype)

    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    print(f"[DEVICE] Using: {device}", flush=True)
    print(f"[DEVICE] dtype: {dtype}", flush=True)

    if device.type == "cuda":
        print(
            f"[DEVICE] GPU: {torch.cuda.get_device_name(0)}",
            flush=True,
        )

    cfg = build_editor_config(args)

    editor = AudioLDM2Editor(cfg)
    editor.device = str(device)

    move_pipe_everything_to_device(
        editor.pipe,
        device,
        dtype,
    )

    editor.pipe.scheduler.set_timesteps(
        args.train_steps,
        device=device,
    )

    return editor, device, dtype


# ---------------------------------------------------------------------
# Forward diffusion edit
# ---------------------------------------------------------------------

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

    x = zT.clone().to(
        device=device,
        dtype=dtype,
    )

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
            eps = eps.to(
                device=device,
                dtype=dtype,
            )

        x = (
            editor.pipe.scheduler
            .step(
                eps,
                t,
                x,
                **extra_step_kwargs,
            )
            .prev_sample
        )

        x = x.to(
            device=device,
            dtype=dtype,
        )

    return x


# ---------------------------------------------------------------------
# Encode the two prompts once per job
# ---------------------------------------------------------------------

def encode_prompts(
    editor: AudioLDM2Editor,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:

    branches = {}

    print("[INFO] Encoding edit prompts...", flush=True)

    for label, prompt in EDIT_PROMPTS.items():

        print(
            f'  {label:10s} -> "{prompt}"',
            flush=True,
        )

        move_pipe_everything_to_device(
            editor.pipe,
            device,
            dtype,
        )

        editor.pipe.scheduler.set_timesteps(
            args.train_steps,
            device=device,
        )

        branch = editor.encode_prompt(
            prompt,
            args.negative_prompt,
        )

        branches[label] = recursive_to_device(
            branch,
            device,
            dtype,
        )

    return branches


# ---------------------------------------------------------------------
# Output filenames
# ---------------------------------------------------------------------

def output_path(
    audio_path: Path,
    output_dir: Path,
    label: str,
) -> Path:

    return output_dir / f"{audio_path.stem}_{label}.wav"


# ---------------------------------------------------------------------
# Process files
# ---------------------------------------------------------------------

def process_files(
    editor: AudioLDM2Editor,
    args: argparse.Namespace,
    files: list[Path],
    branches: dict,
    device: torch.device,
    dtype: torch.dtype,
) -> None:

    for file_idx, audio_path in enumerate(files, start=1):

        print("", flush=True)
        print("=" * 70, flush=True)

        print(
            f"[SOURCE {file_idx}/{len(files)}] "
            f"{audio_path.name}",
            flush=True,
        )

        neutral_path = output_path(
            audio_path,
            args.output_dir,
            "neutral",
        )

        edit_paths = {
            label: output_path(
                audio_path,
                args.output_dir,
                label,
            )
            for label in EDIT_PROMPTS
        }

        # ---------------------------------------------------------
        # Save original as *_neutral.wav
        # ---------------------------------------------------------

        if args.overwrite or not neutral_path.exists():

            try:
                shutil.copy2(
                    audio_path,
                    neutral_path,
                )

                print(
                    f"[NEUTRAL] {neutral_path.name}",
                    flush=True,
                )

            except Exception:
                print(
                    f"[ERROR] Could not copy neutral: "
                    f"{audio_path}",
                    flush=True,
                )
                traceback.print_exc()

        else:
            print(
                f"[SKIP] {neutral_path.name}",
                flush=True,
            )

        # ---------------------------------------------------------
        # Determine which edits are missing
        # ---------------------------------------------------------

        pending = [
            label
            for label, path in edit_paths.items()
            if args.overwrite or not path.exists()
        ]

        if not pending:
            print(
                "[SKIP] Both edits already exist.",
                flush=True,
            )
            continue

        # ---------------------------------------------------------
        # Invert source ONCE
        # ---------------------------------------------------------

        try:

            move_pipe_everything_to_device(
                editor.pipe,
                device,
                dtype,
            )

            editor.pipe.scheduler.set_timesteps(
                args.train_steps,
                device=device,
            )

            print(
                f'[INVERT] prompt="{args.invert_prompt}"',
                flush=True,
            )

            encoded = editor.encode_and_invert_audio(
                str(audio_path),
                invert_prompt=args.invert_prompt,
            )

            zT = encoded["zT"].to(
                device=device,
                dtype=dtype,
            )

            wav_len = encoded["wav_len"]
            sr = int(encoded.get("sr", 16000))

        except Exception:

            print(
                f"[ERROR] Inversion failed: {audio_path}",
                flush=True,
            )

            traceback.print_exc()

            if device.type == "cuda":
                torch.cuda.empty_cache()

            gc.collect()
            continue

        # ---------------------------------------------------------
        # Generate tranquil + maniacal from SAME zT
        # ---------------------------------------------------------

        for label in pending:

            prompt = EDIT_PROMPTS[label]
            out_path = edit_paths[label]

            print(
                f'[EDIT] {label} -> "{prompt}"',
                flush=True,
            )

            try:

                move_pipe_everything_to_device(
                    editor.pipe,
                    device,
                    dtype,
                )

                editor.pipe.scheduler.set_timesteps(
                    args.train_steps,
                    device=device,
                )

                timesteps = (
                    editor.pipe.scheduler.timesteps.to(device)
                )

                extra_step_kwargs = (
                    editor.pipe.prepare_extra_step_kwargs(
                        generator=None,
                        eta=args.eta,
                    )
                )

                extra_step_kwargs = recursive_to_device(
                    extra_step_kwargs,
                    device,
                    dtype,
                )

                z_edit = forward_edit(
                    editor=editor,
                    zT=zT,
                    branch=branches[label],
                    timesteps=timesteps,
                    extra_step_kwargs=extra_step_kwargs,
                    cfg_scale=args.cfg_scale,
                    device=device,
                    dtype=dtype,
                )

                move_pipe_everything_to_device(
                    editor.pipe,
                    device,
                    dtype,
                )

                wav = decode_latents_to_audio(
                    editor.pipe,
                    z_edit,
                    wav_len=wav_len,
                )

                wav_np = safe_audio_array(wav)

                sf.write(
                    str(out_path),
                    wav_np,
                    sr,
                )

                print(
                    f"[SAVED] {out_path.name}",
                    flush=True,
                )

                del z_edit, wav, wav_np

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                gc.collect()

            except Exception:

                print(
                    f"[ERROR] Edit failed: "
                    f"{audio_path.name} / {label}",
                    flush=True,
                )

                traceback.print_exc()

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                gc.collect()

        del encoded, zT

        if device.type == "cuda":
            torch.cuda.empty_cache()

        gc.collect()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    args = parse_args()

    print(
        f"[START] SCRIPT_VERSION={SCRIPT_VERSION}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {args.input_dir}"
        )

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            "shard_index must satisfy "
            "0 <= shard_index < num_shards"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Find all input files
    # -------------------------------------------------------------

    files = list_audio_files(
        args.input_dir,
        args.recursive,
    )

    if args.limit > 0:
        files = files[:args.limit]

    if not files:
        raise RuntimeError(
            f"No audio files found in {args.input_dir}"
        )

    total_files = len(files)

    # -------------------------------------------------------------
    # SLURM sharding
    #
    # shard 0: 0, N, 2N, ...
    # shard 1: 1, N+1, ...
    # etc.
    # -------------------------------------------------------------

    files = files[
        args.shard_index :: args.num_shards
    ]

    print(
        f"[INFO] Total input files: {total_files}",
        flush=True,
    )

    print(
        f"[INFO] Shard: "
        f"{args.shard_index}/{args.num_shards}",
        flush=True,
    )

    print(
        f"[INFO] Files on this shard: {len(files)}",
        flush=True,
    )

    for f in files:
        print(f"  - {f.name}", flush=True)

    # -------------------------------------------------------------
    # Nothing assigned to this array job
    # -------------------------------------------------------------

    if not files:
        print(
            "[INFO] No files assigned to this shard. Exiting.",
            flush=True,
        )
        return

    # -------------------------------------------------------------
    # Load AudioLDM2
    # -------------------------------------------------------------

    editor, device, dtype = prepare_editor(args)

    # Encode tranquil/maniacal only once for this job
    branches = encode_prompts(
        editor,
        args,
        device,
        dtype,
    )

    # Process assigned source sounds
    process_files(
        editor,
        args,
        files,
        branches,
        device,
        dtype,
    )

    print("", flush=True)
    print("[DONE]", flush=True)
    print(
        f"Output directory: {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()