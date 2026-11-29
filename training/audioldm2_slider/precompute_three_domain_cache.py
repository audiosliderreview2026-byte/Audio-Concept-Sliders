#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from audioldm2_slider import (
    EditorConfig,
    AudioLDM2Editor,
    TrainerConfig,
    LoRASliderTrainer,
)

from audioldm2_slider.dataset_three_domains import (
    load_three_domain_dataset,
)


# ============================================================================
# Arguments
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Precompute AudioLDM2 inversion cache for the simplified "
            "negative / neutral / positive dataset."
        )
    )

    # ------------------------------------------------------------------
    # Model / dataset
    # ------------------------------------------------------------------

    p.add_argument(
        "--model_path",
        required=True,
    )

    p.add_argument(
        "--dataset_root",
        required=True,
    )

    p.add_argument(
        "--negative_dir",
        default="negative",
    )

    p.add_argument(
        "--neutral_dir",
        default="neutral",
    )

    p.add_argument(
        "--positive_dir",
        default="positive",
    )

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    p.add_argument(
        "--cache_dir",
        required=True,
        help=(
            "Shared directory in which all array tasks write "
            "their cached .pt files."
        ),
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute cache files that already exist.",
    )

    # ------------------------------------------------------------------
    # AudioLDM2 / inversion
    # ------------------------------------------------------------------

    p.add_argument(
        "--steps",
        type=int,
        default=200,
    )

    p.add_argument(
        "--target_audio_length_s",
        type=float,
        default=10.0,
    )

    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
    )

    p.add_argument(
        "--invert_prompt",
        default="",
        help=(
            "Prompt used during inversion. Keep this identical "
            "when subsequently training from this cache."
        ),
    )

    # ------------------------------------------------------------------
    # Dataset split
    #
    # The split itself is actually irrelevant for caching because we
    # cache all three domains, but keeping these values identical to
    # training makes the setup reproducible.
    # ------------------------------------------------------------------

    p.add_argument(
        "--val_fraction",
        type=float,
        default=0.1,
    )

    p.add_argument(
        "--split_seed",
        type=int,
        default=0,
    )

    # ------------------------------------------------------------------
    # Parallelization
    # ------------------------------------------------------------------

    p.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of parallel SLURM array tasks.",
    )

    p.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="Index of this SLURM array task.",
    )

    return p.parse_args()


# ============================================================================
# Dataset utilities
# ============================================================================

def collect_all_audio_paths(
    train_rows,
    val_rows,
):
    """
    Collect every unique WAV appearing in the three-domain dataset.

    Each identity contributes at most:

        negative
        neutral
        positive

    The resulting paths are sorted so that sharding is deterministic.
    """

    paths = set()

    for row in train_rows + val_rows:

        for domain in (
            "negative",
            "neutral",
            "positive",
        ):

            path = row.get(
                f"{domain}_path"
            )

            if path is not None:
                paths.add(
                    str(Path(path).resolve())
                )

    return sorted(paths)


def make_cache_entries(paths):
    """
    precompute_latent_cache() collects paths from keys such as
    source_path / target_path.

    A minimal source_path entry is therefore sufficient.
    """

    return [
        {
            "source_path": path,
        }
        for path in paths
    ]


# ============================================================================
# Main
# ============================================================================

def main():

    args = parse_args()

    dataset_root = Path(
        args.dataset_root
    )

    cache_dir = Path(
        args.cache_dir
    )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {dataset_root}"
        )

    if args.num_shards < 1:
        raise ValueError(
            "--num_shards must be >= 1"
        )

    if not (
        0 <= args.shard_index < args.num_shards
    ):
        raise ValueError(
            "--shard_index must satisfy "
            "0 <= shard_index < num_shards"
        )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================================================================
    # Dataset
    # ==================================================================

    print("")
    print("=" * 80)
    print("Loading three-domain dataset")
    print("=" * 80)

    train_rows, val_rows = (
        load_three_domain_dataset(
            dataset_root,
            negative_dir=args.negative_dir,
            neutral_dir=args.neutral_dir,
            positive_dir=args.positive_dir,
            val_fraction=args.val_fraction,
            seed=args.split_seed,
            require_complete_triplets=True,
        )
    )

    all_paths = collect_all_audio_paths(
        train_rows,
        val_rows,
    )

    print("")
    print(
        f"Train identities:       {len(train_rows)}"
    )

    print(
        f"Validation identities:  {len(val_rows)}"
    )

    print(
        f"Unique WAVs:            {len(all_paths)}"
    )

    # ==================================================================
    # Deterministic sharding
    # ==================================================================

    shard_paths = all_paths[
        args.shard_index
        ::args.num_shards
    ]

    print("")
    print("=" * 80)
    print("Cache shard")
    print("=" * 80)

    print(
        f"Number of shards:       {args.num_shards}"
    )

    print(
        f"Current shard:          {args.shard_index}"
    )

    print(
        f"WAVs on this shard:     {len(shard_paths)}"
    )

    print(
        f"Cache directory:        {cache_dir}"
    )

    print(
        f"Inversion prompt:       {args.invert_prompt!r}"
    )

    print(
        f"DDIM steps:             {args.steps}"
    )

    print(
        f"Audio length:           "
        f"{args.target_audio_length_s}s"
    )

    if len(shard_paths) == 0:

        print(
            "\nNothing assigned to this shard."
        )

        return

    print("")
    print("Assigned files:")

    for path in shard_paths:
        print(
            f"  {Path(path).name}"
        )

    # ==================================================================
    # Load AudioLDM2
    #
    # IMPORTANT:
    # No LoRA is injected here.
    #
    # We want a clean base-model inversion cache. This also avoids the
    # LoRA-during-inversion bug we found earlier.
    # ==================================================================

    print("")
    print("=" * 80)
    print("Loading AudioLDM2")
    print("=" * 80)

    editor_cfg = EditorConfig(
        model_path=args.model_path,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
        target_audio_length_s=args.target_audio_length_s,
    )

    editor = AudioLDM2Editor(
        editor_cfg
    )

    # ==================================================================
    # Trainer
    #
    # We only need its cache utilities. No optimizer or LoRA is needed.
    # ==================================================================

    trainer_cfg = TrainerConfig(
        training_regime="paired_audio",

        train_steps=args.steps,
        train_audio_length_s=args.target_audio_length_s,
        train_max_new_tokens=args.max_new_tokens,

        # These can remain empty in paired-audio mode.
        prompt_target="",
        prompt_neutral="",
        prompt_positive="",
        prompt_negative="",

        num_epochs=1,
    )

    trainer = LoRASliderTrainer(
        editor,
        trainer_cfg,
    )

    # ==================================================================
    # Cache
    # ==================================================================

    entries = make_cache_entries(
        shard_paths
    )

    print("")
    print("=" * 80)
    print("Starting inversion")
    print("=" * 80)

    trainer.precompute_latent_cache(
        entries,
        invert_prompt=args.invert_prompt,
        cache_dir=cache_dir,
        store_wav=False,
        overwrite=args.overwrite,
    )

    # ==================================================================
    # Cleanup
    # ==================================================================

    del trainer
    del editor

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("")
    print("=" * 80)
    print("Shard finished successfully")
    print("=" * 80)

    print(
        f"Shard:       "
        f"{args.shard_index}/{args.num_shards}"
    )

    print(
        f"WAVs:        {len(shard_paths)}"
    )

    print(
        f"Cache:       {cache_dir}"
    )


if __name__ == "__main__":
    main()