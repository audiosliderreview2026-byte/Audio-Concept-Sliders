#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from audioldm2_slider import (
    EditorConfig,
    AudioLDM2Editor,
    LoRAConfig,
    TrainerConfig,
    LoRASliderTrainer,
    build_dataset_pairs,
    make_bidirectional_samples,
)

from audioldm2_slider.dataset import (
    # Original instrument helpers
    build_dataset_unpaired,
    make_unpaired_directional_samples,

    # Surface dataset helpers
    build_surface_dataset_unpaired,
    make_surface_unpaired_directional_samples,

    # Original paired emotion dataset
    build_emotion_dataset_paired,

    # Adjective-based emotion dataset
    build_emotion_adjective_dataset_unpaired,
    make_emotion_adjective_directional_samples,
    EMOTION_CALM_ADJECTIVES,
    EMOTION_ANGRY_ADJECTIVES,
    EMOTION_ALL_ADJECTIVES,
)


# ============================================================================
# Arguments
# ============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train an AudioLDM2 LoRA concept slider."
    )

    # ------------------------------------------------------------------
    # General
    # ------------------------------------------------------------------

    p.add_argument(
        "--model_path",
        required=True,
        help="Path or Hugging Face identifier for the AudioLDM2 model.",
    )

    p.add_argument(
        "--dataset_root",
        default=None,
        help="Root directory of the training dataset.",
    )

    # ------------------------------------------------------------------
    # Original instrument dataset
    # ------------------------------------------------------------------

    p.add_argument(
        "--train_songs",
        nargs="*",
        default=[],
    )

    p.add_argument(
        "--val_songs",
        nargs="*",
        default=[],
    )

    # ------------------------------------------------------------------
    # Training regime
    # ------------------------------------------------------------------

    p.add_argument(
        "--training_regime",
        choices=[
            "prompt",
            "prompt_free_paired",
        ],
        default="prompt",
        help=(
            "Training objective. "
            "'prompt' learns a concept direction defined by positive/negative "
            "text prompts. 'prompt_free_paired' learns directly from paired "
            "source/target audio examples."
        ),
    )

    # ------------------------------------------------------------------
    # Parallel latent-cache construction
    # ------------------------------------------------------------------

    p.add_argument(
        "--precompute_only",
        action="store_true",
        help=(
            "Only precompute the latent inversion cache, then exit "
            "without starting LoRA training."
        ),
    )

    p.add_argument(
        "--cache_num_shards",
        type=int,
        default=1,
        help=(
            "Split latent-cache precomputation into this many shards. "
            "Useful with a SLURM array."
        ),
    )

    p.add_argument(
        "--cache_shard_index",
        type=int,
        default=0,
        help="Index of the latent-cache shard handled by this process.",
    )

    # ------------------------------------------------------------------
    # Prompt-based concept definition
    # ------------------------------------------------------------------
    #
    # For the prompt-based regime:
    #
    #   target:
    #       Conditioning used by the LoRA-edited prediction.
    #
    #   neutral:
    #       Anchor prediction around which the concept direction is added.
    #
    #   positive / negative:
    #       Define the semantic slider direction.
    #
    # For the current emotion experiment we intentionally use:
    #
    #   target   = ""
    #   neutral  = ""
    #   positive = "maniacal footsteps"
    #   negative = "tranquil footsteps"
    #
    # Thus target/neutral introduce no additional semantic sentence.
    # ------------------------------------------------------------------

    p.add_argument(
        "--prompt_target",
        default="",
        help=(
            "Target conditioning prompt used by the LoRA branch. "
            "Leave empty for empty-string conditioning."
        ),
    )

    p.add_argument(
        "--prompt_neutral",
        default="",
        help=(
            "Neutral anchor prompt used to construct the concept target. "
            "Leave empty for empty-string conditioning."
        ),
    )

    p.add_argument(
        "--prompt_positive",
        default="",
        help=(
            "Positive endpoint of the semantic slider direction, "
            "e.g. 'maniacal footsteps'. Required for training_regime=prompt."
        ),
    )

    p.add_argument(
        "--prompt_negative",
        default="",
        help=(
            "Negative endpoint of the semantic slider direction, "
            "e.g. 'tranquil footsteps'. Required for training_regime=prompt."
        ),
    )

    # ------------------------------------------------------------------
    # Synthetic Gaussian-latent training (no dataset / no inversion)
    # ------------------------------------------------------------------
    p.add_argument("--synthetic_mode", choices=["option_a", "option_b"], default=None,
                   help="option_a: zT->neutral z0->re-noise to t; option_b: zT->neutral partial denoise directly to t.")
    p.add_argument("--synthetic_train_samples_per_epoch", type=int, default=200)
    p.add_argument("--synthetic_val_samples", type=int, default=20)
    p.add_argument("--synthetic_seed", type=int, default=46)
    p.add_argument("--synthetic_direction_scale", type=float, default=1.0)
    p.add_argument("--synthetic_two_sided_neutral", action="store_true",
                   help="Use neutral->positive for +1 and neutral->negative for -1 instead of one bipolar direction.")

    # ------------------------------------------------------------------
    # Training hyperparameters
    # ------------------------------------------------------------------

    p.add_argument(
        "--train_steps",
        type=int,
        default=50,
    )

    p.add_argument(
        "--train_cfg_scale",
        type=float,
        default=3.5,
    )

    p.add_argument(
        "--identity_loss_weight",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--pair_loss_weight",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--separation_loss_weight",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--separation_margin",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--num_epochs",
        type=int,
        default=5,
    )

    p.add_argument(
        "--lr_lora",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--max_train_pairs",
        type=int,
        default=8,
        help=(
            "Maximum number of training pairs/items per domain. "
            "For emotion_adjectives this corresponds to the maximum "
            "number of audio items per pole."
        ),
    )

    p.add_argument(
        "--max_val_pairs",
        type=int,
        default=4,
        help=(
            "Maximum number of validation pairs/items per domain. "
            "For emotion_adjectives this corresponds to the maximum "
            "number of audio items per pole."
        ),
    )

    p.add_argument(
        "--out_dir",
        default="lora_slider_training",
    )

    # ------------------------------------------------------------------
    # LoRA
    # ------------------------------------------------------------------

    p.add_argument(
        "--lora_rank",
        type=int,
        default=4,
    )

    p.add_argument(
        "--lora_alpha",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--lora_dropout",
        type=float,
        default=0.0,
    )

    # ------------------------------------------------------------------
    # AudioLDM2 / inversion
    # ------------------------------------------------------------------

    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
    )

    p.add_argument(
        "--target_audio_length_s",
        type=float,
        default=10.0,
    )

    p.add_argument(
        "--invert_prompt",
        default="",
        help=(
            "Prompt used for DDIM inversion. This is independent of "
            "prompt_target/prompt_neutral and of the slider endpoint prompts."
        ),
    )

    p.add_argument(
        "--cache_dir",
        default=None,
        help=(
            "Directory used to save/load inverted latent representations."
        ),
    )

    p.add_argument(
        "--store_wav",
        action="store_true",
    )

    # ------------------------------------------------------------------
    # Inference examples
    #
    # Retained for compatibility with scripts/configurations that use
    # these arguments. The current training script itself does not render
    # examples after training.
    # ------------------------------------------------------------------

    p.add_argument(
        "--save_inference_examples",
        type=int,
        default=2,
    )

    p.add_argument(
        "--strengths",
        nargs="+",
        type=float,
        default=[
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
        ],
    )

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    p.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to a LoRA checkpoint (.pt) to load before training.",
    )

    # ------------------------------------------------------------------
    # Paired / unpaired
    # ------------------------------------------------------------------

    p.add_argument(
        "--data_regime",
        choices=[
            "paired",
            "unpaired",
        ],
        default="paired",
        help=(
            "Use aligned paired samples or train from unpaired domain sets."
        ),
    )

    # ------------------------------------------------------------------
    # Dataset type
    # ------------------------------------------------------------------

    p.add_argument(
        "--dataset_type",
        choices=[
            "instrument",
            "surface",
            "emotion",
            "emotion_adjectives",
        ],
        default="instrument",
        help=(
            "Dataset structure:\n"
            "  instrument          original instrument dataset\n"
            "  surface             leaves/wooden-stairs dataset\n"
            "  emotion             original paired calm/angry dataset\n"
            "  emotion_adjectives  adjective-based calm/angry dataset"
        ),
    )

    # ------------------------------------------------------------------
    # Surface dataset options
    # ------------------------------------------------------------------

    p.add_argument(
        "--surface_negative_domain",
        default="leaves",
    )

    p.add_argument(
        "--surface_positive_domain",
        default="wooden_stairs_up",
    )

    p.add_argument(
        "--surface_val_fraction",
        type=float,
        default=0.1,
    )

    p.add_argument(
        "--surface_split_seed",
        type=int,
        default=0,
    )

    # ------------------------------------------------------------------
    # Emotion options
    #
    # Used by:
    #   dataset_type=emotion
    #   dataset_type=emotion_adjectives
    # ------------------------------------------------------------------

    p.add_argument(
        "--emotion_negative_domain",
        default="calm",
    )

    p.add_argument(
        "--emotion_positive_domain",
        default="angry",
    )

    p.add_argument(
        "--emotion_val_fraction",
        type=float,
        default=0.1,
    )

    p.add_argument(
        "--emotion_split_seed",
        type=int,
        default=0,
    )

    # ------------------------------------------------------------------
    # Emotion adjective subset
    # ------------------------------------------------------------------

    p.add_argument(
        "--emotion_adjectives",
        nargs="*",
        default=None,
        help=(
            "Subset of emotion adjectives to use with "
            "--dataset_type emotion_adjectives. "
            "If omitted, all available adjectives are used."
        ),
    )

    # ------------------------------------------------------------------
    # Null-text optimization
    # ------------------------------------------------------------------

    p.add_argument(
        "--use_nti",
        action="store_true",
        help="Use per-sample null-text optimization during LoRA training.",
    )

    p.add_argument(
        "--nti_cache_dir",
        default=None,
    )

    p.add_argument(
        "--nti_inner_steps",
        type=int,
        default=5,
    )

    p.add_argument(
        "--nti_lr",
        type=float,
        default=1e-2,
    )

    p.add_argument(
        "--nti_prompt",
        default="",
    )

    p.add_argument(
        "--nti_optimize",
        choices=[
            "pu",
            "gu",
            "both",
        ],
        default="gu",
    )

    p.add_argument(
        "--nti_overwrite",
        action="store_true",
    )

    return p.parse_args()


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root) if args.dataset_root is not None else None
    out_dir = Path(args.out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================================================================
    # Basic validation
    # ==================================================================

    if args.synthetic_mode is None:
        if dataset_root is None or not dataset_root.is_dir():
            raise FileNotFoundError(
                f"Dataset root does not exist: {dataset_root}"
            )

    if (
        args.training_regime == "prompt_free_paired"
        and args.data_regime != "paired"
    ):
        raise ValueError(
            "--training_regime prompt_free_paired "
            "currently requires --data_regime paired."
        )

    # Positive and negative text endpoints are the teacher direction in
    # the prompt-based regime. Do not silently invent them.
    if args.training_regime == "prompt":

        if not args.prompt_positive.strip():
            raise ValueError(
                "--prompt_positive must be explicitly provided "
                "when --training_regime prompt."
            )

        if not args.prompt_negative.strip():
            raise ValueError(
                "--prompt_negative must be explicitly provided "
                "when --training_regime prompt."
            )

    # ==================================================================
    # Editor
    # ==================================================================

    print("=" * 80)
    print("Loading editor...")
    print("=" * 80)

    editor_cfg = EditorConfig(
        model_path=args.model_path,
        steps=args.train_steps,
        max_new_tokens=args.max_new_tokens,
        target_audio_length_s=args.target_audio_length_s,
    )

    editor = AudioLDM2Editor(
        editor_cfg
    )

    # ==================================================================
    # LoRA
    # ==================================================================

    print("")
    print("=" * 80)
    print("Injecting LoRA...")
    print("=" * 80)

    lora_cfg = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )

    editor.inject_lora(
        lora_cfg,
        verbose=True,
    )

    # ==================================================================
    # Resume checkpoint
    # ==================================================================

    if args.resume_from is not None:

        ckpt_path = Path(
            args.resume_from
        )

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}"
            )

        print("")
        print("=" * 80)
        print("Loading existing LoRA checkpoint")
        print("=" * 80)

        print(
            f"Checkpoint: {ckpt_path}"
        )

        state_dict = torch.load(
            ckpt_path,
            map_location="cpu",
        )

        missing, unexpected = (
            editor.pipe.unet.load_state_dict(
                state_dict,
                strict=False,
            )
        )

        print("Loaded checkpoint.")
        print(f"Missing keys:    {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")

    # ==================================================================
    # Synthetic sampled-zT training: bypass dataset, cache and inversion
    # ==================================================================
    if args.synthetic_mode is not None:
        if not args.prompt_positive.strip() or not args.prompt_negative.strip():
            raise ValueError("Synthetic training requires --prompt_positive and --prompt_negative.")
        if not args.prompt_neutral.strip():
            raise ValueError("Synthetic training requires an explicit --prompt_neutral (e.g. 'footsteps').")

        print("" )
        print("=" * 80)
        print("Synthetic Gaussian-latent training")
        print("=" * 80)
        print("mode:             ", args.synthetic_mode)
        print("neutral prompt:   ", repr(args.prompt_neutral))
        print("positive prompt:  ", repr(args.prompt_positive))
        print("negative prompt:  ", repr(args.prompt_negative))
        print("two-sided neutral:", args.synthetic_two_sided_neutral)
        print("direction scale:  ", args.synthetic_direction_scale)
        print("NO dataset will be loaded; NO inversion/cache will be performed.")

        trainer_cfg = TrainerConfig(
            dataset_root="",
            training_regime="prompt",
            prompt_target=args.prompt_neutral,
            prompt_neutral=args.prompt_neutral,
            prompt_positive=args.prompt_positive,
            prompt_negative=args.prompt_negative,
            train_audio_length_s=args.target_audio_length_s,
            train_cfg_scale=args.train_cfg_scale,
            train_steps=args.train_steps,
            train_max_new_tokens=args.max_new_tokens,
            separation_loss_weight=args.separation_loss_weight,
            separation_margin=args.separation_margin,
            num_epochs=args.num_epochs,
            lr_lora=args.lr_lora,
            out_dir=str(out_dir),
            synthetic_mode=args.synthetic_mode,
            synthetic_train_samples_per_epoch=args.synthetic_train_samples_per_epoch,
            synthetic_val_samples=args.synthetic_val_samples,
            synthetic_seed=args.synthetic_seed,
            synthetic_two_sided_neutral=args.synthetic_two_sided_neutral,
            synthetic_direction_scale=args.synthetic_direction_scale,
        )
        trainer = LoRASliderTrainer(editor, trainer_cfg)
        trainer.debug_prompt_config()
        history = trainer.train_synthetic()
        history_path = out_dir / "history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print("Saved history:", history_path)
        return

    # ==================================================================
    # Dataset
    # ==================================================================

    print("")
    print("=" * 80)
    print("Building dataset entries...")
    print("=" * 80)

    print(
        f"dataset_type     = {args.dataset_type}"
    )

    print(
        f"data_regime      = {args.data_regime}"
    )

    print(
        f"training_regime  = {args.training_regime}"
    )

    print(
        f"dataset_root     = {dataset_root}"
    )

    # ==================================================================
    # 1. Original instrument dataset
    # ==================================================================

    if args.dataset_type == "instrument":

        if len(args.train_songs) == 0:
            raise ValueError(
                "--train_songs must be provided when "
                "--dataset_type instrument is used."
            )

        # --------------------------------------------------------------
        # Paired
        # --------------------------------------------------------------

        if args.data_regime == "paired":

            train_entries = build_dataset_pairs(
                dataset_root,
                args.train_songs,
                max_pairs=args.max_train_pairs,
            )

            val_entries = build_dataset_pairs(
                dataset_root,
                args.val_songs,
                max_pairs=args.max_val_pairs,
            )

            train_samples = make_bidirectional_samples(
                train_entries
            )

            val_samples = make_bidirectional_samples(
                val_entries
            )

            print(
                "train pairs:",
                len(train_entries),
            )

            print(
                "val pairs:",
                len(val_entries),
            )

            print(
                "train samples:",
                len(train_samples),
            )

            print(
                "val samples:",
                len(val_samples),
            )

        # --------------------------------------------------------------
        # Unpaired
        # --------------------------------------------------------------

        else:

            train_entries = build_dataset_unpaired(
                dataset_root,
                args.train_songs,
                max_items_per_domain=args.max_train_pairs,
            )

            val_entries = build_dataset_unpaired(
                dataset_root,
                args.val_songs,
                max_items_per_domain=args.max_val_pairs,
            )

            train_samples = (
                make_unpaired_directional_samples(
                    train_entries
                )
            )

            val_samples = (
                make_unpaired_directional_samples(
                    val_entries
                )
            )

            print(
                "train piano items:",
                len(train_entries["piano"]),
            )

            print(
                "train guitar items:",
                len(train_entries["guitar"]),
            )

            print(
                "val piano items:",
                len(val_entries["piano"]),
            )

            print(
                "val guitar items:",
                len(val_entries["guitar"]),
            )

            print(
                "train samples:",
                len(train_samples),
            )

            print(
                "val samples:",
                len(val_samples),
            )

    # ==================================================================
    # 2. Surface dataset
    # ==================================================================

    elif args.dataset_type == "surface":

        if args.data_regime != "unpaired":
            raise ValueError(
                "--dataset_type surface "
                "requires --data_regime unpaired."
            )

        if args.training_regime != "prompt":
            raise ValueError(
                "--dataset_type surface "
                "supports only --training_regime prompt."
            )

        train_entries = (
            build_surface_dataset_unpaired(
                dataset_root,
                split="train",
                negative_domain=args.surface_negative_domain,
                positive_domain=args.surface_positive_domain,
                max_items_per_domain=args.max_train_pairs,
                val_fraction=args.surface_val_fraction,
                split_seed=args.surface_split_seed,
            )
        )

        val_entries = (
            build_surface_dataset_unpaired(
                dataset_root,
                split="val",
                negative_domain=args.surface_negative_domain,
                positive_domain=args.surface_positive_domain,
                max_items_per_domain=args.max_val_pairs,
                val_fraction=args.surface_val_fraction,
                split_seed=args.surface_split_seed,
            )
        )

        train_samples = (
            make_surface_unpaired_directional_samples(
                train_entries,
                negative_domain=args.surface_negative_domain,
                positive_domain=args.surface_positive_domain,
            )
        )

        val_samples = (
            make_surface_unpaired_directional_samples(
                val_entries,
                negative_domain=args.surface_negative_domain,
                positive_domain=args.surface_positive_domain,
            )
        )

        print(
            f"train {args.surface_negative_domain}:",
            len(
                train_entries[
                    args.surface_negative_domain
                ]
            ),
        )

        print(
            f"train {args.surface_positive_domain}:",
            len(
                train_entries[
                    args.surface_positive_domain
                ]
            ),
        )

        print(
            f"val {args.surface_negative_domain}:",
            len(
                val_entries[
                    args.surface_negative_domain
                ]
            ),
        )

        print(
            f"val {args.surface_positive_domain}:",
            len(
                val_entries[
                    args.surface_positive_domain
                ]
            ),
        )

        print(
            "train samples:",
            len(train_samples),
        )

        print(
            "val samples:",
            len(val_samples),
        )

    # ==================================================================
    # 3. Existing paired emotion dataset
    # ==================================================================

    elif args.dataset_type == "emotion":

        if args.data_regime != "paired":
            raise ValueError(
                "--dataset_type emotion "
                "requires --data_regime paired."
            )

        train_entries = (
            build_emotion_dataset_paired(
                dataset_root,
                split="train",
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
                max_pairs=args.max_train_pairs,
                val_fraction=args.emotion_val_fraction,
                split_seed=args.emotion_split_seed,
            )
        )

        val_entries = (
            build_emotion_dataset_paired(
                dataset_root,
                split="val",
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
                max_pairs=args.max_val_pairs,
                val_fraction=args.emotion_val_fraction,
                split_seed=args.emotion_split_seed,
            )
        )

        # The paired-emotion dataset helper retains legacy internal
        # compatibility keys expected by make_bidirectional_samples().
        # These are dataset-internal names and are unrelated to prompt
        # configuration.
        train_samples = make_bidirectional_samples(
            train_entries
        )

        val_samples = make_bidirectional_samples(
            val_entries
        )

        print(
            "train pairs:",
            len(train_entries),
        )

        print(
            "val pairs:",
            len(val_entries),
        )

        print(
            "train samples:",
            len(train_samples),
        )

        print(
            "val samples:",
            len(val_samples),
        )

    # ==================================================================
    # 4. Adjective-based emotion dataset
    # ==================================================================

    elif args.dataset_type == "emotion_adjectives":

        # --------------------------------------------------------------
        # This dataset represents two distributions rather than
        # one-to-one calm/angry pairs.
        # --------------------------------------------------------------

        if args.data_regime != "unpaired":
            raise ValueError(
                "--dataset_type emotion_adjectives "
                "requires --data_regime unpaired."
            )

        if args.training_regime != "prompt":
            raise ValueError(
                "--dataset_type emotion_adjectives "
                "currently requires --training_regime prompt."
            )

        # --------------------------------------------------------------
        # Choose adjective subset
        # --------------------------------------------------------------

        if args.emotion_adjectives is None:

            selected_adjectives = list(
                EMOTION_ALL_ADJECTIVES
            )

        else:

            selected_adjectives = list(
                args.emotion_adjectives
            )

        # Do not allow:
        #
        #   --emotion_adjectives
        #
        # with no following adjectives.
        if len(selected_adjectives) == 0:
            raise ValueError(
                "--emotion_adjectives was provided but "
                "contains no adjectives."
            )

        unknown_adjectives = sorted(
            set(selected_adjectives)
            - set(EMOTION_ALL_ADJECTIVES)
        )

        if unknown_adjectives:

            raise ValueError(
                "Unknown emotion adjectives:\n"
                f"  {unknown_adjectives}\n\n"
                "Allowed adjectives:\n"
                f"  {EMOTION_ALL_ADJECTIVES}"
            )

        selected_calm = [
            adjective
            for adjective
            in EMOTION_CALM_ADJECTIVES
            if adjective in selected_adjectives
        ]

        selected_angry = [
            adjective
            for adjective
            in EMOTION_ANGRY_ADJECTIVES
            if adjective in selected_adjectives
        ]

        if len(selected_calm) == 0:
            raise ValueError(
                "At least one calm adjective must be "
                "selected for emotion_adjectives."
            )

        if len(selected_angry) == 0:
            raise ValueError(
                "At least one angry adjective must be "
                "selected for emotion_adjectives."
            )

        print("")
        print(
            "Selected calm adjectives:"
        )

        for adjective in selected_calm:
            print(
                f"  - {adjective}"
            )

        print(
            "Selected angry adjectives:"
        )

        for adjective in selected_angry:
            print(
                f"  - {adjective}"
            )

        print(
            f"Total selected adjectives: "
            f"{len(selected_adjectives)}"
        )

        # --------------------------------------------------------------
        # IMPORTANT:
        #
        # No prompt defaults are created here.
        #
        # prompt_positive / prompt_negative must be explicitly supplied
        # on the command line. This keeps the semantic teacher direction
        # an explicit experimental choice.
        # --------------------------------------------------------------

        # --------------------------------------------------------------
        # Build train/validation distributions.
        #
        # dataset.py performs the split at the base-sound level, so
        # adjective versions of the same original sound cannot leak
        # between train and validation.
        # --------------------------------------------------------------

        train_entries = (
            build_emotion_adjective_dataset_unpaired(
                dataset_root,
                split="train",
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
                adjectives=selected_adjectives,
                max_items_per_domain=args.max_train_pairs,
                val_fraction=args.emotion_val_fraction,
                split_seed=args.emotion_split_seed,
            )
        )

        val_entries = (
            build_emotion_adjective_dataset_unpaired(
                dataset_root,
                split="val",
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
                adjectives=selected_adjectives,
                max_items_per_domain=args.max_val_pairs,
                val_fraction=args.emotion_val_fraction,
                split_seed=args.emotion_split_seed,
            )
        )

        # --------------------------------------------------------------
        # Direction convention:
        #
        #   +1 : negative domain -> positive domain
        #   -1 : positive domain -> negative domain
        #
        # For the current experiment:
        #
        #   +1 : calm  -> angry
        #   -1 : angry -> calm
        # --------------------------------------------------------------

        train_samples = (
            make_emotion_adjective_directional_samples(
                train_entries,
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
            )
        )

        val_samples = (
            make_emotion_adjective_directional_samples(
                val_entries,
                negative_domain=args.emotion_negative_domain,
                positive_domain=args.emotion_positive_domain,
            )
        )

        print("")

        print(
            f"train {args.emotion_negative_domain} items:",
            len(
                train_entries[
                    args.emotion_negative_domain
                ]
            ),
        )

        print(
            f"train {args.emotion_positive_domain} items:",
            len(
                train_entries[
                    args.emotion_positive_domain
                ]
            ),
        )

        print(
            f"val {args.emotion_negative_domain} items:",
            len(
                val_entries[
                    args.emotion_negative_domain
                ]
            ),
        )

        print(
            f"val {args.emotion_positive_domain} items:",
            len(
                val_entries[
                    args.emotion_positive_domain
                ]
            ),
        )

        print(
            "train directional samples:",
            len(train_samples),
        )

        print(
            "val directional samples:",
            len(val_samples),
        )

    else:

        raise RuntimeError(
            f"Unhandled dataset type: "
            f"{args.dataset_type}"
        )

    # ==================================================================
    # Sanity checks
    # ==================================================================

    if len(train_samples) == 0:
        raise RuntimeError(
            "Training dataset contains zero samples."
        )

    if len(val_samples) == 0:
        print(
            "[WARNING] Validation dataset contains zero samples."
        )

    # ==================================================================
    # Configuration summary
    # ==================================================================

    print("")
    print("=" * 80)
    print("Dataset summary")
    print("=" * 80)

    print(
        f"Training samples:   {len(train_samples)}"
    )

    print(
        f"Validation samples: {len(val_samples)}"
    )

    print("")
    print("Prompt configuration supplied by command line:")
    print(
        f"  prompt_target   = {args.prompt_target!r}"
    )
    print(
        f"  prompt_neutral  = {args.prompt_neutral!r}"
    )
    print(
        f"  prompt_positive = {args.prompt_positive!r}"
    )
    print(
        f"  prompt_negative = {args.prompt_negative!r}"
    )

    print("")
    print("Loss configuration:")
    print(
        f"  train_cfg_scale        = {args.train_cfg_scale}"
    )
    print(
        f"  separation_loss_weight = {args.separation_loss_weight}"
    )
    print(
        f"  pair_loss_weight       = {args.pair_loss_weight}"
    )
    print(
        f"  identity_loss_weight   = {args.identity_loss_weight}"
    )
    print(
        f"  separation_margin      = {args.separation_margin}"
    )

    # ==================================================================
    # Trainer config
    # ==================================================================

    trainer_cfg = TrainerConfig(
        dataset_root=str(dataset_root),

        train_songs=args.train_songs,
        val_songs=args.val_songs,

        training_regime=args.training_regime,

        prompt_target=args.prompt_target,
        prompt_neutral=args.prompt_neutral,
        prompt_positive=args.prompt_positive,
        prompt_negative=args.prompt_negative,

        train_audio_length_s=args.target_audio_length_s,
        train_cfg_scale=args.train_cfg_scale,
        train_steps=args.train_steps,
        train_max_new_tokens=args.max_new_tokens,

        identity_loss_weight=args.identity_loss_weight,
        pair_loss_weight=args.pair_loss_weight,
        separation_loss_weight=args.separation_loss_weight,
        separation_margin=args.separation_margin,

        num_epochs=args.num_epochs,
        lr_lora=args.lr_lora,

        max_train_pairs=args.max_train_pairs,
        max_val_pairs=args.max_val_pairs,

        out_dir=str(out_dir),

        use_null_text_optimization=args.use_nti,
        nti_cache_dir_name=args.nti_cache_dir,
        nti_inner_steps=args.nti_inner_steps,
        nti_lr=args.nti_lr,
        nti_prompt=args.nti_prompt,
        nti_optimize=args.nti_optimize,
        nti_overwrite=args.nti_overwrite,
    )

    trainer = LoRASliderTrainer(
        editor,
        trainer_cfg,
    )

    # ------------------------------------------------------------------
    # Verify what trainer.py actually resolved.
    #
    # This is particularly important for experiments using empty target
    # and neutral prompts: the output should remain '' and must not
    # contain automatically generated preservation sentences.
    # ------------------------------------------------------------------

    print("")
    print("=" * 80)
    print("Resolved trainer prompt configuration")
    print("=" * 80)

    trainer.debug_prompt_config()

    if args.training_regime == "prompt":

        (
            resolved_target,
            resolved_neutral,
            resolved_positive,
            resolved_negative,
        ) = trainer._resolve_default_prompts()

        # Positive/negative must survive resolution.
        if resolved_positive != args.prompt_positive.strip():
            raise RuntimeError(
                "Resolved positive prompt differs from the requested "
                f"prompt: {resolved_positive!r} != "
                f"{args.prompt_positive.strip()!r}"
            )

        if resolved_negative != args.prompt_negative.strip():
            raise RuntimeError(
                "Resolved negative prompt differs from the requested "
                f"prompt: {resolved_negative!r} != "
                f"{args.prompt_negative.strip()!r}"
            )

        # Empty target/neutral should remain empty with the new trainer.
        if (
            args.prompt_target.strip() == ""
            and resolved_target != ""
        ):
            raise RuntimeError(
                "Empty --prompt_target was replaced by trainer.py with "
                f"{resolved_target!r}. "
                "The modified trainer.py is probably not being used."
            )

        if (
            args.prompt_neutral.strip() == ""
            and resolved_neutral != ""
        ):
            raise RuntimeError(
                "Empty --prompt_neutral was replaced by trainer.py with "
                f"{resolved_neutral!r}. "
                "The modified trainer.py is probably not being used."
            )

    # ==================================================================
    # Latent inversion cache
    # ==================================================================

    print("")
    print("=" * 80)
    print("Precomputing/loading latent cache...")
    print("=" * 80)

    if args.cache_dir is not None:
        print(
            f"Latent cache directory: "
            f"{args.cache_dir}"
        )

    print(
        f"Inversion prompt: "
        f"{args.invert_prompt!r}"
    )

    all_entries_for_cache = (
        train_samples
        + val_samples
    )

    # ------------------------------------------------------------------
    # Optional cache sharding
    # ------------------------------------------------------------------

    if args.cache_num_shards < 1:
        raise ValueError(
            "--cache_num_shards must be >= 1."
        )

    if not (
        0 <= args.cache_shard_index
        < args.cache_num_shards
    ):
        raise ValueError(
            "--cache_shard_index must satisfy "
            "0 <= cache_shard_index < cache_num_shards."
        )

    if args.cache_num_shards > 1:

        total_cache_entries = len(
            all_entries_for_cache
        )

        cache_entries = all_entries_for_cache[
            args.cache_shard_index
            :: args.cache_num_shards
        ]

        print("")
        print(
            f"Parallel cache shard: "
            f"{args.cache_shard_index} / "
            f"{args.cache_num_shards}"
        )

        print(
            f"Full dataset contains "
            f"{total_cache_entries} cache entries."
        )

        print(
            f"This process will handle "
            f"{len(cache_entries)} entries."
        )

    else:

        cache_entries = (
            all_entries_for_cache
        )

    trainer.precompute_latent_cache(
        cache_entries,
        invert_prompt=args.invert_prompt,
        cache_dir=args.cache_dir,
        store_wav=args.store_wav,
    )

    # ------------------------------------------------------------------
    # Cache-only mode
    # ------------------------------------------------------------------

    if args.precompute_only:

        print("")
        print("=" * 80)
        print(
            "Latent-cache precomputation finished."
        )
        print("=" * 80)

        print(
            f"Processed cache shard "
            f"{args.cache_shard_index} / "
            f"{args.cache_num_shards}"
        )

        print(
            "Exiting because --precompute_only "
            "was specified."
        )

        return

    # ------------------------------------------------------------------
    # IMPORTANT cache check
    #
    # In normal training mode every source/target referenced by the
    # complete train+validation sample set must be present in memory.
    #
    # Cache sharding is intended for --precompute_only jobs. A later
    # non-sharded training job can then load all cached files.
    # ------------------------------------------------------------------

    required_paths = trainer._collect_audio_paths_from_entries(
        all_entries_for_cache
    )

    missing_from_memory = [
        path
        for path in required_paths
        if path not in trainer.latent_cache
    ]

    if missing_from_memory:

        raise RuntimeError(
            "Training cannot start because not all required latent-cache "
            "items are loaded into this process.\n"
            f"Missing items: {len(missing_from_memory)}\n\n"
            "If you used cache sharding, run the shards with "
            "--precompute_only first, then launch a normal training job "
            "with --cache_num_shards 1 so all cached latents are loaded."
        )

    # ==================================================================
    # Optional null-text optimization
    # ==================================================================

    if args.use_nti:

        print("")
        print("=" * 80)
        print(
            "Starting / loading "
            "per-sample null-text optimization cache..."
        )
        print("=" * 80)

        print(
            f"NTI inner steps: "
            f"{args.nti_inner_steps}"
        )

        print(
            f"NTI lr:          "
            f"{args.nti_lr}"
        )

        print(
            f"NTI optimize:    "
            f"{args.nti_optimize}"
        )

        print(
            f"NTI prompt:      "
            f"{args.nti_prompt!r}"
        )

        print(
            f"NTI cache:       "
            f"{args.nti_cache_dir}"
        )

        trainer.precompute_null_text_cache(
            all_entries_for_cache,
            cache_dir=args.nti_cache_dir,
            overwrite=args.nti_overwrite,
        )

    # ==================================================================
    # Training
    # ==================================================================

    print("")
    print("=" * 80)
    print("Starting training...")
    print("=" * 80)

    history = trainer.train(
        train_samples,
        val_samples=val_samples,
    )

    # ==================================================================
    # Save history
    # ==================================================================

    history_path = (
        out_dir
        / "history.json"
    )

    with open(
        history_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            history,
            f,
            indent=2,
        )

    print("")
    print("=" * 80)
    print("Done.")
    print("=" * 80)

    print(
        f"Output directory: "
        f"{out_dir}"
    )

    print(
        f"History: "
        f"{history_path}"
    )


if __name__ == "__main__":
    main()