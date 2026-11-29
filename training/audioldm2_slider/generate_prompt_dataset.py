#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audioldm2_slider import (
    EditorConfig,
    AudioLDM2Editor,
)


# ============================================================================
# Prompt definitions
# ============================================================================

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


# Structure:
#
#   PROMPTS[pole][condition] = text prompt
#
# This makes the output hierarchy explicit and easy to extend later.

PROMPTS = {
    "neutral": {
        "footsteps": "footsteps",
    },

    "calm": {
        adjective: f"{adjective} footsteps"
        for adjective in CALM_ADJECTIVES
    },

    "angry": {
        adjective: f"{adjective} footsteps"
        for adjective in ANGRY_ADJECTIVES
    },
}


# ============================================================================
# Arguments
# ============================================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Generate matched AudioLDM2 samples for neutral, calm, "
            "and angry footstep prompts using identical random seeds "
            "across all prompt conditions."
        )
    )

    p.add_argument(
        "--model_path",
        required=True,
    )

    p.add_argument(
        "--output_dir",
        required=True,
    )

    p.add_argument(
        "--num_samples",
        type=int,
        default=200,
        help=(
            "Number of random seeds. "
            "Each seed is evaluated under all prompt conditions."
        ),
    )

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

    p.add_argument(
        "--steps",
        type=int,
        default=200,
    )

    p.add_argument(
        "--cfg_scale",
        type=float,
        default=3.5,
    )

    p.add_argument(
        "--audio_length_s",
        type=float,
        default=10.0,
    )

    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
    )

    p.add_argument(
        "--base_seed",
        type=int,
        default=0,
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    return p.parse_args()


# ============================================================================
# Audio extraction
# ============================================================================

def extract_audio(output):
    """
    Handle the common diffusers AudioPipelineOutput formats.
    """

    if hasattr(output, "audios"):

        audio = output.audios

    elif (
        isinstance(output, dict)
        and "audios" in output
    ):

        audio = output["audios"]

    else:

        raise RuntimeError(
            "Could not find generated audio in pipeline output."
        )

    audio = np.asarray(audio)

    # Usually:
    #
    #   [batch, samples]
    #
    # or:
    #
    #   [batch, channels, samples]

    if audio.ndim >= 2:
        audio = audio[0]

    if audio.ndim == 2:

        # Convert channels to mono if necessary.

        if audio.shape[0] <= 2:
            audio = audio.mean(axis=0)

        else:
            audio = audio.mean(axis=-1)

    audio = np.asarray(
        audio,
        dtype=np.float32,
    ).reshape(-1)

    return audio


# ============================================================================
# Output directory construction
# ============================================================================

def build_output_directories(
    output_dir: Path,
):
    """
    Construct:

        output_dir/
            neutral/
                footsteps/

            calm/
                soft/
                gentle/
                ...
                tranquil/
                ...

            angry/
                violent/
                angry/
                ...
                maniacal/
                ...

    Returns:

        output_dirs[pole][condition] -> Path
    """

    output_dirs = {}

    for pole, conditions in PROMPTS.items():

        output_dirs[pole] = {}

        for condition in conditions:

            directory = (
                output_dir
                / pole
                / condition
            )

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_dirs[pole][condition] = directory

    return output_dirs


# ============================================================================
# Main
# ============================================================================

def main():

    args = parse_args()

    # ------------------------------------------------------------------
    # Validate sharding
    # ------------------------------------------------------------------

    if args.num_shards < 1:

        raise ValueError(
            "--num_shards must be >= 1"
        )

    if not (
        0 <= args.shard_index < args.num_shards
    ):

        raise ValueError(
            "shard_index must satisfy "
            "0 <= shard_index < num_shards"
        )

    # ------------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------------

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dirs = (
        build_output_directories(
            output_dir
        )
    )

    # ------------------------------------------------------------------
    # Determine sample indices assigned to this array task
    # ------------------------------------------------------------------

    all_indices = list(
        range(args.num_samples)
    )

    shard_indices = all_indices[
        args.shard_index
        ::args.num_shards
    ]

    # ------------------------------------------------------------------
    # Count prompt conditions
    # ------------------------------------------------------------------

    num_conditions = sum(
        len(conditions)
        for conditions in PROMPTS.values()
    )

    num_calm = len(
        PROMPTS["calm"]
    )

    num_angry = len(
        PROMPTS["angry"]
    )

    # ------------------------------------------------------------------
    # Information
    # ------------------------------------------------------------------

    print("=" * 80)
    print("AudioLDM2 prompt dataset generation")
    print("=" * 80)

    print(
        f"Total seeds:           {args.num_samples}"
    )

    print(
        f"Number of shards:      {args.num_shards}"
    )

    print(
        f"This shard:            {args.shard_index}"
    )

    print(
        f"Seeds this task:       {len(shard_indices)}"
    )

    print(
        f"Prompt conditions:     {num_conditions}"
    )

    print(
        f"  neutral:             1"
    )

    print(
        f"  calm:                {num_calm}"
    )

    print(
        f"  angry:               {num_angry}"
    )

    print(
        f"Diffusion steps:       {args.steps}"
    )

    print(
        f"CFG scale:             {args.cfg_scale}"
    )

    print(
        f"Audio duration:        {args.audio_length_s} s"
    )

    print()

    print("Prompts:")

    for pole, conditions in PROMPTS.items():

        print(
            f"\n  {pole.upper()}"
        )

        for condition, prompt in conditions.items():

            print(
                f"    {condition:12s} -> {prompt!r}"
            )

    print()

    # ==================================================================
    # Load AudioLDM2
    # ==================================================================

    print("=" * 80)
    print("Loading AudioLDM2")
    print("=" * 80)

    # IMPORTANT:
    #
    # No LoRA is injected anywhere in this script.
    #
    # This is pure pretrained AudioLDM2 text-to-audio generation.

    editor_cfg = EditorConfig(
        model_path=args.model_path,
        target_audio_length_s=args.audio_length_s,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
    )

    editor = AudioLDM2Editor(
        editor_cfg
    )

    pipe = editor.pipe

    pipe.set_progress_bar_config(
        disable=False
    )

    device = pipe.device

    print(
        f"Pipeline device: {device}"
    )

    print()

    # ==================================================================
    # Generate
    # ==================================================================

    for n, sample_index in enumerate(
        shard_indices,
        start=1,
    ):

        seed = (
            args.base_seed
            + sample_index
        )

        print()
        print("=" * 80)

        print(
            f"Seed {n}/{len(shard_indices)}"
        )

        print(
            f"Sample index: {sample_index:04d}"
        )

        print(
            f"Seed:         {seed}"
        )

        print("=" * 80)

        # ==============================================================
        # Iterate over semantic poles
        # ==============================================================

        for pole, conditions in PROMPTS.items():

            print()
            print(
                f"--- {pole.upper()} ---"
            )

            # ==========================================================
            # Iterate over adjectives / conditions
            # ==========================================================

            for condition, prompt in conditions.items():

                # ------------------------------------------------------
                # Output filename
                # ------------------------------------------------------

                output_name = (
                    f"{sample_index:04d}"
                    f"__seed_{seed}"
                    f"__{condition}"
                    f".wav"
                )

                output_path = (
                    output_dirs[pole][condition]
                    / output_name
                )

                # ------------------------------------------------------
                # Existing file
                # ------------------------------------------------------

                if (
                    output_path.exists()
                    and not args.overwrite
                ):

                    print(
                        f"  [{condition:12s}] "
                        f"exists -> skip"
                    )

                    continue

                print(
                    f"  [{condition:12s}] "
                    f"{prompt!r}"
                )

                # ======================================================
                # MATCHED RANDOM INITIALIZATION
                #
                # Reset the random generator to exactly the same seed
                # for EVERY condition.
                #
                # Therefore, for sample i:
                #
                #   footsteps
                #   soft footsteps
                #   gentle footsteps
                #   ...
                #   maniacal footsteps
                #   violent footsteps
                #   ...
                #
                # all begin from the same random initial state z_T.
                #
                # Consequently, differences between these generated
                # sounds are attributable to conditioning rather than
                # different initial Gaussian samples.
                # ======================================================

                generator = torch.Generator(
                    device=device
                )

                generator.manual_seed(
                    seed
                )

                # ------------------------------------------------------
                # Generation
                # ------------------------------------------------------

                with torch.inference_mode():

                    result = pipe(
                        prompt=prompt,
                        num_inference_steps=args.steps,
                        guidance_scale=args.cfg_scale,
                        audio_length_in_s=args.audio_length_s,
                        generator=generator,
                    )

                # ------------------------------------------------------
                # Extract waveform
                # ------------------------------------------------------

                audio = extract_audio(
                    result
                )

                # ------------------------------------------------------
                # Defensive normalization
                # ------------------------------------------------------

                peak = float(
                    np.max(
                        np.abs(audio)
                    )
                )

                if peak > 1.0:

                    audio = (
                        audio
                        / peak
                    )

                # ------------------------------------------------------
                # Save
                # ------------------------------------------------------

                # AudioLDM2 normally generates at 16 kHz.
                #
                # We keep this explicit rather than trying to infer
                # sample rate from latent dimensions.

                sample_rate = 16000

                sf.write(
                    str(output_path),
                    audio,
                    sample_rate,
                )

                print(
                    f"      saved: "
                    f"{pole}/{condition}/{output_name}"
                )

                # ------------------------------------------------------
                # Cleanup
                # ------------------------------------------------------

                del result
                del audio
                del generator

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # ==================================================================
    # Finished
    # ==================================================================

    print()
    print("=" * 80)
    print("Finished")
    print("=" * 80)

    print(
        f"Output root: {output_dir}"
    )


if __name__ == "__main__":
    main()