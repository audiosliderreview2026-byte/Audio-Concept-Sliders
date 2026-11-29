#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gc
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

from audioldm2_slider.utils import (
    decode_latents_to_audio,
    save_wav,
)


# ============================================================================
# Arguments
# ============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate AudioLDM2 LoRA-slider evaluation edits from real audio "
            "from a folder of WAV files."
        )
    )

    # Model / checkpoint
    p.add_argument("--model_path", required=True)
    p.add_argument("--lora_checkpoint", required=True)

    # Input / output
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)

    # Student-t distribution
    p.add_argument("--num_edits_per_sound", type=int, default=10)
    p.add_argument("--student_df", type=float, default=3.0)
    p.add_argument("--student_scale", type=float, default=5.0)
    p.add_argument("--student_center", type=float, default=0.0)

    p.add_argument(
        "--seed",
        type=int,
        default=46,
        help=(
            "Base random seed. Each source gets its own deterministic "
            "seed: base_seed + global_source_index."
        ),
    )

    # AudioLDM2 / inference
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--audio_length_s", type=float, default=10.0)

    p.add_argument(
        "--invert_prompt",
        default="footsteps",
        help=(
            "Prompt used only for DDIM inversion. "
            "The same prompt is used for DDIM inversion and reverse denoising. "
            "This is required so alpha=0 is a genuine DDIM round-trip baseline."
        ),
    )

    # LoRA
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Job-array sharding
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)

    # Misc
    p.add_argument("--overwrite", action="store_true")

    return p.parse_args()


# ============================================================================
# LoRA checkpoint loading
# ============================================================================

def load_lora_checkpoint(unet, checkpoint_path: str | Path) -> dict:

    checkpoint_path = Path(checkpoint_path)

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
            "Expected the LoRA checkpoint to contain a state dictionary."
        )

    named_parameters = dict(
        unet.named_parameters()
    )

    loaded = []
    missing_in_model = []
    shape_mismatch = []

    for name, tensor in state.items():

        if (
            "lora_A" not in name
            and "lora_B" not in name
        ):
            continue

        if name not in named_parameters:
            missing_in_model.append(name)
            continue

        parameter = named_parameters[name]

        if tuple(parameter.shape) != tuple(tensor.shape):
            shape_mismatch.append(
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

    if len(loaded) == 0:
        raise RuntimeError(
            "No LoRA tensors were loaded from the checkpoint."
        )

    if shape_mismatch:
        message = "\n".join(
            f"  {name}: checkpoint={src_shape}, model={dst_shape}"
            for name, src_shape, dst_shape in shape_mismatch
        )

        raise RuntimeError(
            "LoRA checkpoint contains shape mismatches:\n"
            + message
        )

    print(
        f"[INFO] Loaded {len(loaded)} LoRA tensors.",
        flush=True,
    )

    if missing_in_model:
        print(
            f"[WARNING] {len(missing_in_model)} LoRA tensors "
            "were not found in the current UNet.",
            flush=True,
        )

    return {
        "num_loaded": len(loaded),
        "num_missing": len(missing_in_model),
    }


# ============================================================================
# Alpha sampling
# ============================================================================

def generate_alpha_values(
    n: int,
    df: float,
    scale: float,
    center: float,
    seed: int,
) -> np.ndarray:
    """
    Draw an unconstrained Student-t sample.

    No clipping or truncation.

    IMPORTANT:
    `seed` is source-specific. Therefore every original sound receives
    its own reproducible set of alpha values.
    """

    rng = np.random.default_rng(seed)

    values = (
        center
        + scale * rng.standard_t(
            df=df,
            size=n,
        )
    )

    return values.astype(np.float64)


# ============================================================================
# Filename utilities
# ============================================================================

def alpha_to_filename(alpha: float) -> str:

    sign = "p" if alpha >= 0 else "m"

    value = (
        f"{abs(alpha):.6f}"
        .replace(".", "p")
    )

    return f"{sign}{value}"


# ============================================================================
# GPU diagnostics
# ============================================================================

def print_gpu_memory(label: str):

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

    free, total = torch.cuda.mem_get_info()

    print(
        f"[GPU] {label}: "
        f"allocated={allocated:.2f} GB | "
        f"reserved={reserved:.2f} GB | "
        f"free={free / 1024**3:.2f}/"
        f"{total / 1024**3:.2f} GB",
        flush=True,
    )


# ============================================================================
# Real-audio reverse trajectory
# ============================================================================

@torch.no_grad()
def forward_from_inverted_latent(
    trainer: LoRASliderTrainer,
    zT: torch.Tensor,
    prompt: str,
    lora_multiplier: float,
) -> torch.Tensor:
    """
    Run the deterministic DDIM reverse trajectory from the inverted zT.

    Crucially, the conditioning prompt is the SAME prompt used for DDIM
    inversion.  The LoRA multiplier is the only quantity changed between
    outputs.  Therefore alpha=0 is the proper base-model round trip:

        wav -> VAE z0 -> DDIM inversion zT -> DDIM reverse -> z0_hat

    For alpha != 0, the same zT and same text conditioning are used, but
    the learned LoRA update is active throughout denoising.
    """
    branch = trainer._encode_branch(prompt)
    x = zT.clone()

    # Explicitly use the trainer scheduler/timesteps configured with the
    # requested number of inference steps and eta=0.
    for t in trainer.timesteps:
        eps = trainer._compute_eps_from_branch(
            x,
            t,
            branch,
            lora_multiplier=float(lora_multiplier),
            cfg_scale=trainer.config.train_cfg_scale,
        )
        x = trainer.pipe.scheduler.step(
            eps,
            t,
            x,
            **trainer.extra_step_kwargs,
        ).prev_sample

    return x


# ============================================================================
# Main
# ============================================================================

def main() -> None:

    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    checkpoint_path = Path(args.lora_checkpoint)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"LoRA checkpoint does not exist: {checkpoint_path}"
        )

    if args.num_shards < 1:
        raise ValueError(
            "--num_shards must be >= 1."
        )

    if not (
        0 <= args.shard_index < args.num_shards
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
    # Discover WAV files
    # ------------------------------------------------------------------

    wav_paths = sorted(
        [
            path
            for path in input_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower() == ".wav"
            )
        ],
        key=lambda p: p.name.lower(),
    )

    if not wav_paths:
        raise RuntimeError(
            f"No WAV files found in {input_dir}"
        )

    # ------------------------------------------------------------------
    # IMPORTANT:
    #
    # Keep global indices BEFORE sharding.
    #
    # Every process sees the same sorted wav_paths, so these indices are
    # stable and independent of how the job is sharded.
    # ------------------------------------------------------------------

    indexed_wavs = list(
        enumerate(wav_paths)
    )

    shard_items = indexed_wavs[
        args.shard_index
        ::args.num_shards
    ]

    print("=" * 80, flush=True)
    print("Slider evaluation generation", flush=True)
    print("=" * 80, flush=True)

    print(
        f"Input directory:       {input_dir}",
        flush=True,
    )

    print(
        f"Output directory:      {output_dir}",
        flush=True,
    )

    print(
        f"LoRA checkpoint:       {checkpoint_path}",
        flush=True,
    )

    print(
        f"Total input WAVs:      {len(wav_paths)}",
        flush=True,
    )

    print(
        f"Array shards:          {args.num_shards}",
        flush=True,
    )

    print(
        f"This shard:            {args.shard_index}",
        flush=True,
    )

    print(
        f"WAVs assigned:         {len(shard_items)}",
        flush=True,
    )

    if not shard_items:
        print(
            "[INFO] Nothing assigned to this shard.",
            flush=True,
        )
        return

    for global_index, path in shard_items:
        print(
            f"  [{global_index:03d}] {path.name}",
            flush=True,
        )

    # ==================================================================
    # Build AudioLDM2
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
    # Inject LoRA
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
    # Inference helper
    # ==================================================================

    trainer_cfg = TrainerConfig(
        training_regime="prompt",

        prompt_target="",
        prompt_neutral=args.invert_prompt,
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
    # Manifest
    # ==================================================================

    manifest_path = (
        output_dir
        / f"manifest_task_{args.shard_index:03d}.csv"
    )

    manifest_rows = []

    # ==================================================================
    # Sources
    # ==================================================================

    for source_number, (
        global_source_index,
        audio_path,
    ) in enumerate(
        shard_items,
        start=1,
    ):

        # ==============================================================
        # UNIQUE BUT REPRODUCIBLE ALPHAS FOR THIS SOURCE
        # ==============================================================

        source_seed = (
            args.seed
            + global_source_index
        )

        sampled_alpha_values = generate_alpha_values(
            n=args.num_edits_per_sound,
            df=args.student_df,
            scale=args.student_scale,
            center=args.student_center,
            seed=source_seed,
        )

        # Always add an explicit identity / round-trip control.
        # This is NOT counted in --num_edits_per_sound, so the default
        # produces 10 Student-t edits + 1 alpha=0 reconstruction.
        alpha_values = np.concatenate([
            np.asarray([0.0], dtype=np.float64),
            sampled_alpha_values,
        ])

        print("")
        print("=" * 80, flush=True)

        print(
            f"Source {source_number}/{len(shard_items)}",
            flush=True,
        )

        print(
            f"Global source index: {global_source_index}",
            flush=True,
        )

        print(
            f"Input:               {audio_path}",
            flush=True,
        )

        print(
            f"Source alpha seed:   {source_seed}",
            flush=True,
        )

        print(
            f"Alpha range:         "
            f"{alpha_values.min():+.6f} "
            f"to {alpha_values.max():+.6f}",
            flush=True,
        )

        print("=" * 80, flush=True)

        # ==============================================================
        # INVERT ORIGINAL ONCE
        # ==============================================================

        print(
            f"Inverting original once with "
            f"prompt {args.invert_prompt!r}...",
            flush=True,
        )

        with torch.inference_mode():

            encoded = (
                editor.encode_and_invert_audio(
                    str(audio_path),
                    invert_prompt=args.invert_prompt,
                )
            )

        zT = (
            encoded["zT"]
            .detach()
            .to(
                editor.pipe.device,
                dtype=torch.float32,
            )
        )

        sr = int(
            encoded["sr"]
        )

        wav_len = int(
            encoded["wav_len"]
        )

        # We only need zT, sr and wav_len from here onward.
        del encoded

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print_gpu_memory(
            "after original inversion"
        )

        # ==============================================================
        # alpha=0 round-trip + Student-t slider edits
        # ==============================================================

        for edit_index, alpha_np in enumerate(
            alpha_values
        ):

            alpha = float(
                alpha_np
            )

            alpha_tag = alpha_to_filename(
                alpha
            )

            output_name = (
                f"{audio_path.stem}"
                f"__edit_{edit_index:02d}"
                f"__alpha_{alpha_tag}"
                f".wav"
            )

            output_path = (
                output_dir
                / output_name
            )

            print(
                f"[{edit_index + 1:02d}/"
                f"{len(alpha_values):02d}] "
                f"alpha={alpha:+.6f}",
                flush=True,
            )

            if (
                output_path.exists()
                and not args.overwrite
            ):

                print(
                    "    already exists; skipping",
                    flush=True,
                )

                manifest_rows.append(
                    {
                        "source_file": audio_path.name,
                        "source_stem": audio_path.stem,
                        "global_source_index": global_source_index,
                        "source_seed": source_seed,
                        "edit_index": edit_index,
                        "alpha": alpha,
                        "output_file": output_name,
                        "status": "existing",
                    }
                )

                continue

            # ----------------------------------------------------------
            # Reverse denoising from the same inverted zT
            # ----------------------------------------------------------

            with torch.inference_mode():

                z0_edit = (
                    forward_from_inverted_latent(
                        trainer,
                        zT,
                        prompt=args.invert_prompt,
                        lora_multiplier=alpha,
                    )
                )

                wav_edit = (
                    decode_latents_to_audio(
                        editor.pipe,
                        z0_edit,
                        wav_len=wav_len,
                    )
                )

            save_wav(
                output_path,
                wav_edit,
                sr,
            )

            manifest_rows.append(
                {
                    "source_file": audio_path.name,
                    "source_stem": audio_path.stem,
                    "global_source_index": global_source_index,
                    "source_seed": source_seed,
                    "edit_index": edit_index,
                    "alpha": alpha,
                    "output_file": output_name,
                    "status": "generated",
                }
            )

            del z0_edit
            del wav_edit

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ==============================================================
        # Source cleanup
        # ==============================================================

        del zT
        del alpha_values

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print_gpu_memory(
            "after source cleanup"
        )

    # ==================================================================
    # Save manifest
    # ==================================================================

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_file",
                "source_stem",
                "global_source_index",
                "source_seed",
                "edit_index",
                "alpha",
                "output_file",
                "status",
            ],
        )

        writer.writeheader()
        writer.writerows(
            manifest_rows
        )

    print("")
    print("=" * 80, flush=True)
    print("Finished", flush=True)
    print("=" * 80, flush=True)

    print(
        f"Generated/checked edits: {len(manifest_rows)}",
        flush=True,
    )

    print(
        f"Manifest: {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()