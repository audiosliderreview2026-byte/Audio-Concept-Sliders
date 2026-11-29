#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import inspect
import json
import traceback
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import soundfile as sf
import torch

from audioldm2_slider.diffusion import predict_eps_cfg
from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
from audioldm2_slider.utils import decode_latents_to_audio


SCRIPT_VERSION = "2026-09-04-adjective-second-pass-v1"


# ---------------------------------------------------------------------
# Adjective sets
# ---------------------------------------------------------------------

CALM_ADJECTIVES = [
    "soft",
    "gentle",
    "steady",
    "mellow",
    "soothing",
    "relaxed",
    "calm",
    "tranquil",
    "pleasant",
    "easygoing",
]

ANGRY_ADJECTIVES = [
    "violent",
    "angry",
    "ferocious",
    "aggressive",
    "crazed",
    "maniacal",
    "explosive",
    "panicky",
    "shrill",
    "rushed",
]

ALL_ADJECTIVES = CALM_ADJECTIVES + ANGRY_ADJECTIVES

POLE = {
    **{a: "calm" for a in CALM_ADJECTIVES},
    **{a: "angry" for a in ANGRY_ADJECTIVES},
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
        "--input_root",
        type=Path,
        required=True,
        help=(
            "Root of the FIRST adjective edits. Expected structure: "
            "input_root/calm/<adjective>/*.wav and "
            "input_root/angry/<adjective>/*.wav"
        ),
    )

    p.add_argument(
        "--output_root",
        type=Path,
        required=True,
        help=(
            "Root directory for the second-pass edits. "
            "The calm/angry/adjective hierarchy is preserved."
        ),
    )

    p.add_argument(
        "--adjective",
        type=str,
        default=None,
        choices=ALL_ADJECTIVES,
        help=(
            "Optional: process only one adjective. "
            "Useful for a SLURM array with one adjective per task."
        ),
    )

    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--editor_config_json", type=Path, default=None)

    p.add_argument("--train_steps", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=3.5)
    p.add_argument("--eta", type=float, default=0.0)

    p.add_argument("--device", type=str, default="cuda")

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
        default="",
    )

    # "more soft footsteps", "more panicky footsteps", etc.
    p.add_argument(
        "--prompt_template",
        type=str,
        default="more {adjective} footsteps",
        help='Prompt template. Must contain "{adjective}".',
    )

    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug_devices", action="store_true")

    # Optional sharding inside the selected adjective(s)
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
# Utilities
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
        [
            p
            for p in folder.glob(pattern)
            if p.is_file()
            and p.suffix.lower() in AUDIO_EXTS
        ]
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
        with open(
            args.editor_config_json,
            "r",
            encoding="utf-8",
        ) as f:
            cfg_kwargs.update(json.load(f))

    if args.model_path is not None:
        cfg_kwargs.setdefault(
            "model_path",
            args.model_path,
        )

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
        obj.to(
            device=device,
            dtype=dtype,
        )

        obj.eval()

        return obj

    if torch.is_tensor(obj):

        if obj.dtype.is_floating_point:
            return obj.to(
                device=device,
                dtype=dtype,
            )

        return obj.to(device=device)

    if isinstance(obj, dict):

        for k, v in list(obj.items()):
            obj[k] = move_obj_to_device(
                v,
                device,
                dtype,
                seen,
            )

        return obj

    if isinstance(obj, list):

        for i, v in enumerate(obj):
            obj[i] = move_obj_to_device(
                v,
                device,
                dtype,
                seen,
            )

        return obj

    if isinstance(obj, tuple):

        return tuple(
            move_obj_to_device(
                v,
                device,
                dtype,
                seen,
            )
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
                comp,
                device,
                dtype,
                seen,
            )

            try:
                setattr(
                    pipe,
                    name,
                    new_comp,
                )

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
                    value,
                    device,
                    dtype,
                    seen,
                )

                setattr(
                    pipe,
                    name,
                    new_value,
                )

            except Exception:
                pass

    if hasattr(pipe, "scheduler"):

        for name, value in list(
            vars(pipe.scheduler).items()
        ):

            if torch.is_tensor(value):

                try:
                    setattr(
                        pipe.scheduler,
                        name,
                        value.to(device),
                    )

                except Exception:
                    pass


def first_param_device(
    module: torch.nn.Module,
) -> str:

    for p in module.parameters(recurse=True):
        return f"{p.device}/{p.dtype}"

    for b in module.buffers(recurse=True):
        return f"{b.device}/{b.dtype}"

    return "no parameters"


def audit_devices(
    editor: AudioLDM2Editor,
    label: str,
) -> None:

    print(
        f"[DEVICE AUDIT] {label}",
        flush=True,
    )

    print(
        f"  editor.device = "
        f"{getattr(editor, 'device', None)}",
        flush=True,
    )

    pipe = editor.pipe

    names = []

    if hasattr(pipe, "components"):
        names.extend(
            list(pipe.components.keys())
        )

    names.extend(
        [
            "unet",
            "vae",
            "text_encoder",
            "text_encoder_2",
            "projection_model",
            "language_model",
            "vocoder",
            "mel_spectrogram",
            "feature_extractor",
        ]
    )

    for name in sorted(set(names)):

        obj = getattr(
            pipe,
            name,
            None,
        )

        if isinstance(obj, torch.nn.Module):

            print(
                f"  pipe.{name}: "
                f"{first_param_device(obj)}",
                flush=True,
            )

    sched = getattr(
        pipe,
        "scheduler",
        None,
    )

    if sched is not None:

        for k, v in vars(sched).items():

            if torch.is_tensor(v):

                print(
                    f"  scheduler.{k}: "
                    f"{v.device}/{v.dtype}",
                    flush=True,
                )


def recursive_to_device(
    x: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:

    if torch.is_tensor(x):

        if x.dtype.is_floating_point:

            return x.to(
                device=device,
                dtype=dtype,
            )

        return x.to(device=device)

    if isinstance(x, tuple):

        return tuple(
            recursive_to_device(
                v,
                device,
                dtype,
            )
            for v in x
        )

    if isinstance(x, list):

        return [
            recursive_to_device(
                v,
                device,
                dtype,
            )
            for v in x
        ]

    if isinstance(x, dict):

        return {
            k: recursive_to_device(
                v,
                device,
                dtype,
            )
            for k, v in x.items()
        }

    return x


def prepare_editor(
    args: argparse.Namespace,
) -> tuple[
    AudioLDM2Editor,
    torch.device,
    torch.dtype,
]:

    device = torch.device(args.device)
    dtype = torch_dtype(args.dtype)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA requested but "
            "torch.cuda.is_available() is False."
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

    editor.device = str(device)

    return editor, device, dtype


# ---------------------------------------------------------------------
# Diffusion forward edit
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

    for i in range(
        len(timesteps) - 1
    ):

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
# One adjective
# ---------------------------------------------------------------------

def process_adjective(
    editor: AudioLDM2Editor,
    args: argparse.Namespace,
    adjective: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:

    pole = POLE[adjective]

    input_dir = (
        args.input_root
        / pole
        / adjective
    )

    output_dir = (
        args.output_root
        / pole
        / adjective
    )

    if not input_dir.is_dir():

        print(
            f"[WARN] Missing input directory: "
            f"{input_dir}",
            flush=True,
        )

        return

    files = list_audio_files(
        input_dir,
        args.recursive,
    )

    if args.limit > 0:
        files = files[:args.limit]

    total_before_sharding = len(files)

    files = files[
        args.shard_index
        :: args.num_shards
    ]

    if not files:

        print(
            f"[WARN] No files assigned for "
            f"{adjective}",
            flush=True,
        )

        return

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prompt = args.prompt_template.format(
        adjective=adjective
    )

    print(
        "",
        flush=True,
    )

    print(
        "=" * 70,
        flush=True,
    )

    print(
        f"[ADJECTIVE] {adjective}",
        flush=True,
    )

    print(
        f"[POLE]      {pole}",
        flush=True,
    )

    print(
        f"[PROMPT]    {prompt}",
        flush=True,
    )

    print(
        f"[INPUT]     {input_dir}",
        flush=True,
    )

    print(
        f"[OUTPUT]    {output_dir}",
        flush=True,
    )

    print(
        f"[FILES]     {len(files)} "
        f"/ {total_before_sharding}",
        flush=True,
    )

    # -------------------------------------------------------------
    # Encode this adjective prompt once.
    # -------------------------------------------------------------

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

    branch = recursive_to_device(
        branch,
        device,
        dtype,
    )

    # -------------------------------------------------------------
    # Process each first-pass edit
    # -------------------------------------------------------------

    for idx, audio_path in enumerate(
        files,
        start=1,
    ):

        if args.recursive:

            rel = audio_path.relative_to(
                input_dir
            )

            out_path = (
                output_dir
                / rel.parent
                / rel.name
            )

        else:

            out_path = (
                output_dir
                / audio_path.name
            )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if (
            out_path.exists()
            and not args.overwrite
        ):

            print(
                f"[{idx}/{len(files)}] "
                f"skip existing: {out_path.name}",
                flush=True,
            )

            continue

        print(
            f"[{idx}/{len(files)}] "
            f"{audio_path.name}",
            flush=True,
        )

        try:

            # -----------------------------------------------------
            # Invert THIS first-pass edited sound.
            # -----------------------------------------------------

            move_pipe_everything_to_device(
                editor.pipe,
                device,
                dtype,
            )

            editor.pipe.scheduler.set_timesteps(
                args.train_steps,
                device=device,
            )

            encoded = (
                editor.encode_and_invert_audio(
                    str(audio_path),
                    invert_prompt=args.invert_prompt,
                )
            )

            zT = encoded["zT"].to(
                device=device,
                dtype=dtype,
            )

            wav_len = encoded["wav_len"]

            sr = int(
                encoded.get(
                    "sr",
                    16000,
                )
            )

            # -----------------------------------------------------
            # Forward edit using e.g.
            # "more panicky footsteps"
            # -----------------------------------------------------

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
                editor.pipe.scheduler
                .timesteps
                .to(device)
            )

            extra_step_kwargs = (
                editor.pipe
                .prepare_extra_step_kwargs(
                    generator=None,
                    eta=args.eta,
                )
            )

            extra_step_kwargs = (
                recursive_to_device(
                    extra_step_kwargs,
                    device,
                    dtype,
                )
            )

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

            # -----------------------------------------------------
            # Decode
            # -----------------------------------------------------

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
                f"    -> {out_path}",
                flush=True,
            )

            del (
                encoded,
                zT,
                z_edit,
                wav,
                wav_np,
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

            gc.collect()

        except Exception:

            print(
                f"[ERROR] Failed on "
                f"{audio_path}",
                flush=True,
            )

            traceback.print_exc()

            if args.debug_devices:
                audit_devices(
                    editor,
                    "after failure",
                )

            if device.type == "cuda":
                torch.cuda.empty_cache()

            gc.collect()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    print(
        f"[START] "
        f"batch_adjective_second_pass_audioldm2.py "
        f"SCRIPT_VERSION={SCRIPT_VERSION}",
        flush=True,
    )

    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.input_root.is_dir():

        raise FileNotFoundError(
            f"input_root does not exist: "
            f"{args.input_root}"
        )

    if "{adjective}" not in args.prompt_template:

        raise ValueError(
            '--prompt_template must contain '
            '"{adjective}".'
        )

    if args.num_shards < 1:

        raise ValueError(
            "--num_shards must be >= 1."
        )

    if not (
        0 <= args.shard_index
        < args.num_shards
    ):

        raise ValueError(
            "--shard_index must satisfy "
            "0 <= shard_index < num_shards."
        )

    # -------------------------------------------------------------
    # Which adjectives?
    # -------------------------------------------------------------

    if args.adjective is not None:

        adjectives = [
            args.adjective
        ]

    else:

        adjectives = (
            ALL_ADJECTIVES
        )

    print(
        f"[INFO] Adjectives to process: "
        f"{adjectives}",
        flush=True,
    )

    # -------------------------------------------------------------
    # Model
    # -------------------------------------------------------------

    editor, device, dtype = prepare_editor(
        args
    )

    if args.debug_devices:

        audit_devices(
            editor,
            "after prepare_editor",
        )

    # -------------------------------------------------------------
    # Run
    # -------------------------------------------------------------

    for adjective in adjectives:

        process_adjective(
            editor=editor,
            args=args,
            adjective=adjective,
            device=device,
            dtype=dtype,
        )

    print(
        "",
        flush=True,
    )

    print(
        "[DONE]",
        flush=True,
    )

    print(
        f"Input root:  {args.input_root}",
        flush=True,
    )

    print(
        f"Output root: {args.output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()