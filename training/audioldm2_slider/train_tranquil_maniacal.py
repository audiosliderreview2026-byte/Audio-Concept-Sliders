#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audioldm2_slider.editor import EditorConfig, AudioLDM2Editor
from audioldm2_slider.lora import LoRAConfig
from audioldm2_slider.trainer import TrainerConfig, LoRASliderTrainer
from audioldm2_slider.dataset import (
    load_three_domain_dataset,
    limit_identities,
    make_paired_axis_samples,
    make_unpaired_axis_samples,
)


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Focused tranquil/neutral/maniacal LoRA training. "
            "One invocation trains exactly ONE slider axis."
        )
    )
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--out_dir", required=True)

    # Physical folder names. Semantic aliases remain negative/neutral/positive
    # internally so the loader stays generic.
    p.add_argument("--tranquil_dir", default="tranquil")
    p.add_argument("--neutral_dir", default="neutral")
    p.add_argument("--maniacal_dir", default="maniacal")

    p.add_argument("--data_regime", choices=["paired", "unpaired"], required=True)
    p.add_argument(
        "--axis",
        choices=["tranquil_maniacal", "tranquil_neutral", "neutral_maniacal"],
        required=True,
        help="Train exactly one adapter. Two-slider experiments call this script twice.",
    )

    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--max_train_identities", type=int, default=200)
    p.add_argument("--max_val_identities", type=int, default=40)

    p.add_argument("--train_steps", type=int, default=200)
    p.add_argument("--train_cfg_scale", type=float, default=3.5)
    p.add_argument("--num_epochs", type=int, default=200)
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--checkpoint_every", type=int, default=1)

    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--max_new_tokens", type=int, default=8)

    # Prompt-teacher settings used only for unpaired training.
    p.add_argument("--prompt_target", default="")
    p.add_argument("--prompt_neutral", default="")
    p.add_argument("--prompt_tranquil", default="tranquil footsteps")
    p.add_argument("--prompt_neutral_endpoint", default="footsteps")
    p.add_argument("--prompt_maniacal", default="maniacal footsteps")

    # Paired-audio objective.
    p.add_argument("--paired_eps_weight", type=float, default=1.0)
    p.add_argument("--paired_x0_weight", type=float, default=0.25)
    p.add_argument("--paired_direction_weight", type=float, default=0.25)

    # Prompt-teacher objective.
    p.add_argument("--identity_loss_weight", type=float, default=0.0)
    p.add_argument("--pair_loss_weight", type=float, default=1.0)
    p.add_argument("--separation_loss_weight", type=float, default=1.0)
    p.add_argument("--separation_margin", type=float, default=0.0)

    p.add_argument("--cache_dir", default=None)
    p.add_argument(
        "--resume_from",
        default=None,
        help=(
            "Prefer training_state_epoch_XXX.pt for exact resume. "
            "LoRA-only .pt files are also accepted but cannot restore optimizer/history."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def axis_spec(args):
    # Convention: +1 always means negative_endpoint -> positive_endpoint.
    if args.axis == "tranquil_maniacal":
        return "negative", "positive", args.prompt_tranquil, args.prompt_maniacal
    if args.axis == "tranquil_neutral":
        return "negative", "neutral", args.prompt_tranquil, args.prompt_neutral_endpoint
    if args.axis == "neutral_maniacal":
        return "neutral", "positive", args.prompt_neutral_endpoint, args.prompt_maniacal
    raise RuntimeError(args.axis)


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    negative_endpoint, positive_endpoint, prompt_negative, prompt_positive = axis_spec(args)

    # -----------------------------------------------------------------
    # Dataset split by identity FIRST, then choose the requested axis.
    # This prevents source identity leakage between train and validation.
    # -----------------------------------------------------------------
    train_rows, val_rows = load_three_domain_dataset(
        dataset_root,
        negative_dir=args.tranquil_dir,
        neutral_dir=args.neutral_dir,
        positive_dir=args.maniacal_dir,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
        require_complete_triplets=True,
    )
    train_rows = limit_identities(train_rows, args.max_train_identities)
    val_rows = limit_identities(val_rows, args.max_val_identities)

    if args.data_regime == "paired":
        train_samples = make_paired_axis_samples(
            train_rows, negative_endpoint, positive_endpoint
        )
        val_samples = make_paired_axis_samples(
            val_rows, negative_endpoint, positive_endpoint
        )
        training_regime = "paired_audio"
    else:
        train_samples = make_unpaired_axis_samples(
            train_rows, negative_endpoint, positive_endpoint
        )
        val_samples = make_unpaired_axis_samples(
            val_rows, negative_endpoint, positive_endpoint
        )
        training_regime = "prompt"

    print("=" * 80)
    print("Tranquil / neutral / maniacal slider training")
    print("=" * 80)
    print("data_regime:       ", args.data_regime)
    print("axis:              ", args.axis)
    print("training_regime:   ", training_regime)
    print("negative endpoint: ", negative_endpoint, repr(prompt_negative))
    print("positive endpoint: ", positive_endpoint, repr(prompt_positive))
    print("train identities:  ", len(train_rows))
    print("val identities:    ", len(val_rows))
    print("train samples:     ", len(train_samples))
    print("val samples:       ", len(val_samples))
    print("IMPORTANT: training caches z0 only; NO DDIM inversion is performed.")

    editor = AudioLDM2Editor(
        EditorConfig(
            model_path=args.model_path,
            steps=args.train_steps,
            max_new_tokens=args.max_new_tokens,
            target_audio_length_s=args.target_audio_length_s,
        )
    )
    editor.inject_lora(
        LoRAConfig(
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        ),
        verbose=True,
    )

    trainer = LoRASliderTrainer(
        editor,
        TrainerConfig(
            dataset_root=str(dataset_root),
            training_regime=training_regime,
            prompt_target=args.prompt_target,
            prompt_neutral=args.prompt_neutral,
            prompt_positive=prompt_positive,
            prompt_negative=prompt_negative,
            train_audio_length_s=args.target_audio_length_s,
            train_cfg_scale=args.train_cfg_scale,
            train_steps=args.train_steps,
            train_max_new_tokens=args.max_new_tokens,
            identity_loss_weight=args.identity_loss_weight,
            pair_loss_weight=args.pair_loss_weight,
            separation_loss_weight=args.separation_loss_weight,
            separation_margin=args.separation_margin,
            paired_eps_weight=args.paired_eps_weight,
            paired_x0_weight=args.paired_x0_weight,
            paired_direction_weight=args.paired_direction_weight,
            num_epochs=args.num_epochs,
            lr_lora=args.lr_lora,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            out_dir=str(out_dir),
            checkpoint_every=args.checkpoint_every,
            seed=args.seed,
            cache_dir_name=None,
            resume_from=args.resume_from,
        ),
    )

    # Cache ONLY the clean VAE latents needed by both objectives.
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else out_dir / "z0_cache"
    )
    trainer.precompute_latent_cache(
        train_samples + val_samples,
        cache_dir=cache_dir,
        store_wav=False,
    )

    history = trainer.train(train_samples, val_samples=val_samples)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Finished:", out_dir)


if __name__ == "__main__":
    main()
