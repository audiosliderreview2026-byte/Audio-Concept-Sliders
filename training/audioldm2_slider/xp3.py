#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import os
import traceback
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from audioldm2_slider import (
    EditorConfig,
    AudioLDM2Editor,
    LoRAConfig,
    TrainerConfig,
    LoRASliderTrainer,
)

from audioldm2_slider.utils import (
    decode_latents_to_audio,
    peak_normalize,
    save_wav,
)


# ============================================================================
# Arguments
# ============================================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Generate AudioLDM2 slider edits and round-trip "
            "identity-preservation edits."
        )
    )

    # Model / checkpoint
    p.add_argument("--model_path", required=True)
    p.add_argument("--lora_checkpoint", required=True)

    # Input / output
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)

    # Student-t sampling
    p.add_argument("--num_edits_per_sound", type=int, default=30)
    p.add_argument("--student_df", type=float, default=3.0)
    p.add_argument("--student_scale", type=float, default=5.0)
    p.add_argument("--student_center", type=float, default=0.0)

    p.add_argument(
        "--seed",
        type=int,
        default=46,
        help=(
            "Base seed. Each original gets source_seed = "
            "base_seed + global_source_index."
        ),
    )

    # AudioLDM2
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--audio_length_s", type=float, default=10.0)
    p.add_argument("--invert_prompt", default="footsteps")

    # LoRA
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Job array
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)

    # Misc
    p.add_argument("--overwrite", action="store_true")

    return p.parse_args()


# ============================================================================
# LoRA checkpoint
# ============================================================================

def load_lora_checkpoint(
    unet,
    checkpoint_path,
):

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"LoRA checkpoint not found: {checkpoint_path}"
        )

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if (
        isinstance(state, dict)
        and "state_dict" in state
        and isinstance(state["state_dict"], dict)
    ):
        state = state["state_dict"]

    if not isinstance(state, dict):
        raise TypeError(
            "Expected checkpoint to contain a state dictionary."
        )

    named_parameters = dict(
        unet.named_parameters()
    )

    loaded = []
    missing = []
    mismatched = []

    for name, tensor in state.items():

        if (
            "lora_A" not in name
            and "lora_B" not in name
        ):
            continue

        if name not in named_parameters:
            missing.append(name)
            continue

        parameter = named_parameters[name]

        if tuple(parameter.shape) != tuple(tensor.shape):

            mismatched.append(
                (
                    name,
                    tuple(tensor.shape),
                    tuple(parameter.shape),
                )
            )

            continue

        parameter.data.copy_(
            tensor.to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
        )

        loaded.append(name)

    if not loaded:
        raise RuntimeError(
            "No LoRA tensors were loaded."
        )

    if mismatched:

        lines = [
            f"{name}: checkpoint={a}, model={b}"
            for name, a, b in mismatched
        ]

        raise RuntimeError(
            "LoRA shape mismatch:\n"
            + "\n".join(lines)
        )

    print(
        f"[INFO] Loaded {len(loaded)} LoRA tensors.",
        flush=True,
    )

    if missing:

        print(
            f"[WARNING] {len(missing)} checkpoint tensors "
            "were not found in the current UNet.",
            flush=True,
        )


# ============================================================================
# Student-t strengths
# ============================================================================

def generate_alpha_values(
    n,
    df,
    scale,
    center,
    seed,
):

    rng = np.random.default_rng(
        seed
    )

    return (
        center
        + scale
        * rng.standard_t(
            df=df,
            size=n,
        )
    ).astype(np.float64)


# ============================================================================
# Filename helpers
# ============================================================================

def alpha_to_filename(alpha):

    sign = (
        "p"
        if alpha >= 0
        else "m"
    )

    value = (
        f"{abs(alpha):.6f}"
        .replace(".", "p")
    )

    return f"{sign}{value}"


# ============================================================================
# GPU diagnostics / cleanup
# ============================================================================

def print_gpu_memory(label):

    if not torch.cuda.is_available():
        return

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    free, total = (
        torch.cuda.mem_get_info()
    )

    print(
        f"[GPU] {label} | "
        f"allocated={allocated:.2f} GB | "
        f"reserved={reserved:.2f} GB | "
        f"free={free / 1024**3:.2f}/"
        f"{total / 1024**3:.2f} GB",
        flush=True,
    )


def cleanup_cuda():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# Audio utilities
# ============================================================================

def load_waveform_mono(path):

    wav, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=False,
    )

    wav = np.asarray(
        wav,
        dtype=np.float32,
    )

    if wav.ndim == 2:
        wav = wav.mean(
            axis=1
        )

    return wav, int(sr)


def resample_if_needed(
    wav,
    sr,
    target_sr,
):

    if sr == target_sr:
        return wav

    print(
        f"  Resampling for metric: "
        f"{sr} -> {target_sr} Hz",
        flush=True,
    )

    wav = librosa.resample(
        wav,
        orig_sr=sr,
        target_sr=target_sr,
    )

    return np.asarray(
        wav,
        dtype=np.float32,
    )


def waveform_cosine_distance(
    wav_a,
    wav_b,
):

    a = np.asarray(
        wav_a,
        dtype=np.float64,
    ).reshape(-1)

    b = np.asarray(
        wav_b,
        dtype=np.float64,
    ).reshape(-1)

    n = min(
        len(a),
        len(b),
    )

    if n == 0:
        return float("nan")

    a = a[:n]
    b = b[:n]

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if (
        norm_a < 1e-12
        or norm_b < 1e-12
    ):
        return float("nan")

    similarity = (
        np.dot(a, b)
        / (norm_a * norm_b)
    )

    similarity = np.clip(
        similarity,
        -1.0,
        1.0,
    )

    return float(
        1.0 - similarity
    )


# ============================================================================
# CSV
# ============================================================================

CSV_FIELDS = [
    "source_file",
    "source_stem",
    "global_source_index",
    "source_seed",
    "edit_index",
    "alpha",
    "reverse_alpha",
    "simple_edit_file",
    "roundtrip_file",
    "waveform_cosine_distance",
    "status",
    "error",
]


def write_task_csv(
    path,
    rows,
):
    """
    Rewrite the complete per-task CSV.

    We call this after every completed/failed alpha so partial progress
    survives if the job later crashes.
    """

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def append_global_csv_locked(
    path,
    rows,
):

    path = Path(path)

    lock_path = Path(
        str(path) + ".lock"
    )

    with open(
        lock_path,
        "w",
        encoding="utf-8",
    ) as lock_file:

        fcntl.flock(
            lock_file.fileno(),
            fcntl.LOCK_EX,
        )

        try:

            file_exists = (
                path.exists()
                and path.stat().st_size > 0
            )

            with open(
                path,
                "a",
                newline="",
                encoding="utf-8",
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=CSV_FIELDS,
                )

                if not file_exists:
                    writer.writeheader()

                writer.writerows(
                    rows
                )

                f.flush()
                os.fsync(
                    f.fileno()
                )

        finally:

            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_UN,
            )


# ============================================================================
# Main
# ============================================================================

def main():

    args = parse_args()

    input_dir = Path(
        args.input_dir
    )

    output_dir = Path(
        args.output_dir
    )

    checkpoint_path = Path(
        args.lora_checkpoint
    )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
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

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Discover originals
    # ------------------------------------------------------------------

    wav_paths = sorted(
        [
            p
            for p in input_dir.iterdir()
            if (
                p.is_file()
                and p.suffix.lower()
                == ".wav"
            )
        ],
        key=lambda p: p.name.lower(),
    )

    if not wav_paths:
        raise RuntimeError(
            f"No WAV files found in {input_dir}"
        )

    # ------------------------------------------------------------------
    # Keep global source index before sharding.
    # ------------------------------------------------------------------

    indexed_wavs = list(
        enumerate(wav_paths)
    )

    shard_items = indexed_wavs[
        args.shard_index
        ::args.num_shards
    ]

    print("=" * 80, flush=True)
    print(
        "Round-trip slider identity evaluation",
        flush=True,
    )
    print("=" * 80, flush=True)

    print(
        f"Total originals:       {len(wav_paths)}",
        flush=True,
    )

    print(
        f"Array task:            "
        f"{args.shard_index}/{args.num_shards}",
        flush=True,
    )

    print(
        f"Sources on this task:  {len(shard_items)}",
        flush=True,
    )

    if not shard_items:

        print(
            "No source assigned to this shard.",
            flush=True,
        )

        return

    # ==================================================================
    # AudioLDM2
    # ==================================================================

    print("")
    print("=" * 80, flush=True)
    print("Loading AudioLDM2", flush=True)
    print("=" * 80, flush=True)

    editor_cfg = EditorConfig(
        model_path=args.model_path,
        target_audio_length_s=args.audio_length_s,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
    )

    editor = AudioLDM2Editor(
        editor_cfg
    )

    # ==================================================================
    # LoRA
    # ==================================================================

    lora_cfg = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )

    editor.inject_lora(
        lora_cfg,
        verbose=True,
    )

    load_lora_checkpoint(
        editor.pipe.unet,
        checkpoint_path,
    )

    # ==================================================================
    # Trainer / inference helper
    # ==================================================================

    trainer_cfg = TrainerConfig(
        training_regime="prompt",

        prompt_target="",
        prompt_neutral="",

        prompt_positive="angry footsteps",
        prompt_negative="calm footsteps",

        train_audio_length_s=args.audio_length_s,
        train_cfg_scale=args.cfg_scale,
        train_steps=args.steps,
        train_max_new_tokens=args.max_new_tokens,

        num_epochs=1,
    )

    trainer = LoRASliderTrainer(
        editor,
        trainer_cfg,
    )

    editor.pipe.unet.to(
        editor.pipe.device,
        dtype=torch.float32,
    )

    editor.pipe.unet.eval()

    print_gpu_memory(
        "model loaded"
    )

    # ==================================================================
    # Results
    # ==================================================================

    task_rows = []

    task_csv = (
        output_dir
        / f"identity_results_task_{args.shard_index:03d}.csv"
    )

    global_csv = (
        output_dir
        / "identity_results.csv"
    )

    # ==================================================================
    # Sources
    # ==================================================================

    for source_number, (
        global_source_index,
        original_path,
    ) in enumerate(
        shard_items,
        start=1,
    ):

        # ==============================================================
        # UNIQUE ALPHAS FOR THIS SOURCE
        # ==============================================================

        source_seed = (
            args.seed
            + global_source_index
        )

        alpha_values = generate_alpha_values(
            n=args.num_edits_per_sound,
            df=args.student_df,
            scale=args.student_scale,
            center=args.student_center,
            seed=source_seed,
        )

        print("")
        print("=" * 80, flush=True)

        print(
            f"Source {source_number}/{len(shard_items)}",
            flush=True,
        )

        print(
            f"Original:            {original_path}",
            flush=True,
        )

        print(
            f"Global source index: {global_source_index}",
            flush=True,
        )

        print(
            f"Source seed:         {source_seed}",
            flush=True,
        )

        print(
            f"Alpha range:         "
            f"{alpha_values.min():+.6f} "
            f"to {alpha_values.max():+.6f}",
            flush=True,
        )

        print("=" * 80, flush=True)

        # --------------------------------------------------------------
        # Original waveform for metric
        # --------------------------------------------------------------

        original_wav, original_sr = (
            load_waveform_mono(
                original_path
            )
        )

        # ==============================================================
        # ORIGINAL INVERSION — ONCE
        # ==============================================================

        print(
            "Inverting original ONCE...",
            flush=True,
        )

        with torch.inference_mode():

            original_encoded = (
                editor.encode_and_invert_audio(
                    str(original_path),
                    invert_prompt=args.invert_prompt,
                )
            )

        original_zT = (
            original_encoded["zT"]
            .detach()
            .to(
                editor.pipe.device,
                dtype=torch.float32,
            )
        )

        original_wav_len = int(
            original_encoded["wav_len"]
        )

        output_sr = int(
            original_encoded["sr"]
        )

        # Everything required has now been extracted.
        del original_encoded

        cleanup_cuda()

        print_gpu_memory(
            "after original inversion"
        )

        # ==============================================================
        # Alpha loop
        # ==============================================================

        for edit_index, alpha_np in enumerate(
            alpha_values
        ):

            alpha = float(
                alpha_np
            )

            reverse_alpha = -alpha

            alpha_tag = alpha_to_filename(
                alpha
            )

            reverse_tag = alpha_to_filename(
                reverse_alpha
            )

            simple_name = (
                f"{original_path.stem}"
                f"__edit_{edit_index:02d}"
                f"__alpha_{alpha_tag}"
                f".wav"
            )

            roundtrip_name = (
                f"{original_path.stem}"
                f"__roundtrip_{edit_index:02d}"
                f"__alpha_{alpha_tag}"
                f"__reverse_{reverse_tag}"
                f".wav"
            )

            simple_path = (
                output_dir
                / simple_name
            )

            roundtrip_path = (
                output_dir
                / roundtrip_name
            )

            print("")
            print(
                f"[{edit_index + 1:02d}/"
                f"{len(alpha_values):02d}] "
                f"{alpha:+.6f} -> "
                f"{reverse_alpha:+.6f}",
                flush=True,
            )

            # ==========================================================
            # Protect each alpha independently.
            # ==========================================================

            try:

                # ======================================================
                # STEP 1 — original -> alpha
                # ======================================================

                if (
                    simple_path.exists()
                    and not args.overwrite
                ):

                    print(
                        "  Simple edit already exists.",
                        flush=True,
                    )

                else:

                    print(
                        f"  Forward edit: alpha={alpha:+.6f}",
                        flush=True,
                    )

                    with torch.inference_mode():

                        z0_simple = (
                            trainer.forward_edit_latent_prompt_free(
                                original_zT,
                                lora_multiplier=alpha,
                            )
                        )

                        wav_simple = (
                            decode_latents_to_audio(
                                editor.pipe,
                                z0_simple,
                                wav_len=original_wav_len,
                            )
                        )

                    wav_simple = (
                        peak_normalize(
                            wav_simple
                        )
                    )

                    save_wav(
                        simple_path,
                        wav_simple,
                        output_sr,
                    )

                    del z0_simple
                    del wav_simple

                    cleanup_cuda()

                print_gpu_memory(
                    "before second inversion"
                )

                # ======================================================
                # STEP 2 — re-invert actual generated edit
                # ======================================================

                print(
                    "  Re-inverting simple edit...",
                    flush=True,
                )

                with torch.inference_mode():

                    edited_encoded = (
                        editor.encode_and_invert_audio(
                            str(simple_path),
                            invert_prompt=args.invert_prompt,
                        )
                    )

                edited_zT = (
                    edited_encoded["zT"]
                    .detach()
                    .to(
                        editor.pipe.device,
                        dtype=torch.float32,
                    )
                )

                edited_wav_len = int(
                    edited_encoded["wav_len"]
                )

                # ------------------------------------------------------
                # IMPORTANT:
                # Delete the inversion dictionary BEFORE reverse forward.
                # ------------------------------------------------------

                del edited_encoded

                cleanup_cuda()

                print_gpu_memory(
                    "after second inversion cleanup"
                )

                # ======================================================
                # STEP 3 — alpha -> -alpha
                # ======================================================

                print(
                    f"  Reverse edit: "
                    f"alpha={reverse_alpha:+.6f}",
                    flush=True,
                )

                with torch.inference_mode():

                    z0_roundtrip = (
                        trainer.forward_edit_latent_prompt_free(
                            edited_zT,
                            lora_multiplier=reverse_alpha,
                        )
                    )

                print(
                    "  Reverse latent generated successfully.",
                    flush=True,
                )

                print_gpu_memory(
                    "after reverse forward"
                )

                # zT is no longer required once reverse forward ends.
                del edited_zT

                cleanup_cuda()

                # ======================================================
                # Decode
                # ======================================================

                with torch.inference_mode():

                    wav_roundtrip = (
                        decode_latents_to_audio(
                            editor.pipe,
                            z0_roundtrip,
                            wav_len=edited_wav_len,
                        )
                    )

                print(
                    "  Round-trip audio decoded successfully.",
                    flush=True,
                )

                del z0_roundtrip

                cleanup_cuda()

                wav_roundtrip = (
                    peak_normalize(
                        wav_roundtrip
                    )
                )

                save_wav(
                    roundtrip_path,
                    wav_roundtrip,
                    output_sr,
                )

                del wav_roundtrip

                cleanup_cuda()

                # ======================================================
                # STEP 4 — identity metric
                # ======================================================

                (
                    roundtrip_wav_saved,
                    roundtrip_sr,
                ) = load_waveform_mono(
                    roundtrip_path
                )

                original_for_metric = (
                    resample_if_needed(
                        original_wav,
                        original_sr,
                        roundtrip_sr,
                    )
                )

                cosine_distance = (
                    waveform_cosine_distance(
                        original_for_metric,
                        roundtrip_wav_saved,
                    )
                )

                print(
                    f"  Waveform cosine distance: "
                    f"{cosine_distance:.8f}",
                    flush=True,
                )

                del roundtrip_wav_saved

                # Do not delete original_wav if resampling returned it.
                if (
                    original_for_metric
                    is not original_wav
                ):
                    del original_for_metric

                # ======================================================
                # Successful result
                # ======================================================

                row = {
                    "source_file": original_path.name,
                    "source_stem": original_path.stem,
                    "global_source_index": global_source_index,
                    "source_seed": source_seed,
                    "edit_index": edit_index,
                    "alpha": alpha,
                    "reverse_alpha": reverse_alpha,
                    "simple_edit_file": simple_name,
                    "roundtrip_file": roundtrip_name,
                    "waveform_cosine_distance": cosine_distance,
                    "status": "success",
                    "error": "",
                }

                task_rows.append(
                    row
                )

                # ------------------------------------------------------
                # Save partial progress immediately.
                # ------------------------------------------------------

                write_task_csv(
                    task_csv,
                    task_rows,
                )

                cleanup_cuda()

                print_gpu_memory(
                    f"end alpha {edit_index}"
                )

            except Exception as exc:

                # ======================================================
                # Record error and continue rather than killing entire
                # source/job.
                # ======================================================

                print(
                    "",
                    flush=True,
                )

                print(
                    f"[ERROR] Alpha {alpha:+.6f} failed:",
                    flush=True,
                )

                traceback.print_exc()

                row = {
                    "source_file": original_path.name,
                    "source_stem": original_path.stem,
                    "global_source_index": global_source_index,
                    "source_seed": source_seed,
                    "edit_index": edit_index,
                    "alpha": alpha,
                    "reverse_alpha": reverse_alpha,
                    "simple_edit_file": simple_name,
                    "roundtrip_file": roundtrip_name,
                    "waveform_cosine_distance": float("nan"),
                    "status": "failed",
                    "error": repr(exc),
                }

                task_rows.append(
                    row
                )

                write_task_csv(
                    task_csv,
                    task_rows,
                )

                # ------------------------------------------------------
                # Clean any tensors that may exist from a partially
                # completed iteration.
                # ------------------------------------------------------

                for variable_name in [
                    "z0_simple",
                    "wav_simple",
                    "edited_encoded",
                    "edited_zT",
                    "z0_roundtrip",
                    "wav_roundtrip",
                    "roundtrip_wav_saved",
                    "original_for_metric",
                ]:

                    if variable_name in locals():

                        try:
                            del locals()[variable_name]
                        except Exception:
                            pass

                cleanup_cuda()

                print_gpu_memory(
                    f"after failure alpha {edit_index}"
                )

                continue

        # ==============================================================
        # Source cleanup
        # ==============================================================

        del original_zT
        del original_wav
        del alpha_values

        cleanup_cuda()

        print_gpu_memory(
            "after source cleanup"
        )

    # ==================================================================
    # Final per-task CSV
    # ==================================================================

    write_task_csv(
        task_csv,
        task_rows,
    )

    print(
        f"Task CSV: {task_csv}",
        flush=True,
    )

    # ==================================================================
    # Global CSV
    # ==================================================================

    append_global_csv_locked(
        global_csv,
        task_rows,
    )

    print(
        f"Global CSV updated: {global_csv}",
        flush=True,
    )

    print("")
    print("=" * 80, flush=True)
    print("Finished", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()