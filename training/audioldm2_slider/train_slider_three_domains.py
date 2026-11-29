#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from audioldm2_slider import EditorConfig, AudioLDM2Editor, LoRAConfig, TrainerConfig, LoRASliderTrainer
from audioldm2_slider.dataset_three_domains import (
    load_three_domain_dataset,
    limit_identities,
    make_paired_bipolar_samples,
    make_paired_axis_samples,
    make_unpaired_bipolar_samples,
)


def parse_args():
    p = argparse.ArgumentParser(description="Simplified three-domain AudioLDM2 slider training.")
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--negative_dir", default="negative")
    p.add_argument("--neutral_dir", default="neutral")
    p.add_argument("--positive_dir", default="positive")

    p.add_argument("--system", choices=["paired_bipolar", "unpaired_bipolar", "paired_dual"], required=True,
                   help="The three experiments: paired one-slider, old-style unpaired one-slider, or paired two-slider.")
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--max_train_identities", type=int, default=None)
    p.add_argument("--max_val_identities", type=int, default=None)

    p.add_argument("--prompt_negative", default="calm footsteps")
    p.add_argument("--prompt_positive", default="angry footsteps")
    p.add_argument("--prompt_target", default="")
    p.add_argument("--prompt_neutral", default="")

    p.add_argument("--train_steps", type=int, default=200)
    p.add_argument("--train_cfg_scale", type=float, default=1.0)
    p.add_argument("--num_epochs", type=int, default=200)
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)

    p.add_argument("--paired_eps_weight", type=float, default=1.0)
    p.add_argument("--paired_x0_weight", type=float, default=0.25)
    p.add_argument("--paired_direction_weight", type=float, default=0.25)

    p.add_argument("--identity_loss_weight", type=float, default=0.0)
    p.add_argument("--pair_loss_weight", type=float, default=1.0)
    p.add_argument("--separation_loss_weight", type=float, default=1.0)
    p.add_argument("--separation_margin", type=float, default=0.0)

    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--invert_prompt", default="")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--cache_only", action="store_true")
    p.add_argument("--cache_num_shards", type=int, default=1)
    p.add_argument("--cache_shard_index", type=int, default=0)
    p.add_argument("--cache_overwrite", action="store_true")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_editor_and_trainer(args, out_dir: Path, regime: str, prompt_negative: str, prompt_positive: str):
    editor = AudioLDM2Editor(EditorConfig(
        model_path=args.model_path,
        steps=args.train_steps,
        max_new_tokens=args.max_new_tokens,
        target_audio_length_s=args.target_audio_length_s,
    ))
    editor.inject_lora(LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout), verbose=True)

    cfg = TrainerConfig(
        training_regime=regime,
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
        seed=args.seed,
    )
    return editor, LoRASliderTrainer(editor, cfg)


def cache_for_samples(trainer, samples, args):
    # Cache is deliberately shared on disk across systems/axes.  Cache keys are
    # path-based, so the same negative/neutral/positive WAV is inverted once.
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = str(Path(args.out_dir) / "latent_cache")
    trainer.precompute_latent_cache(
        samples,
        invert_prompt=args.invert_prompt,
        cache_dir=cache_dir,
        store_wav=False,
        overwrite=args.cache_overwrite,
    )


def train_one(args, name, train_samples, val_samples, regime, prompt_negative, prompt_positive):
    out = Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 80)
    print(f"TRAINING: {name}")
    print(f"regime={regime} train_samples={len(train_samples)} val_samples={len(val_samples)}")
    print("=" * 80)
    editor, trainer = build_editor_and_trainer(args, out, regime, prompt_negative, prompt_positive)
    cache_for_samples(trainer, train_samples + val_samples, args)
    if args.cache_only:
        return
    trainer.train(train_samples, val_samples)
    del trainer, editor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train_rows, val_rows = load_three_domain_dataset(
        args.dataset_root,
        negative_dir=args.negative_dir,
        neutral_dir=args.neutral_dir,
        positive_dir=args.positive_dir,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
        require_complete_triplets=True,
    )
    train_rows = limit_identities(train_rows, args.max_train_identities)
    val_rows = limit_identities(val_rows, args.max_val_identities)

    if args.system == "paired_bipolar":
        train_one(args, "bipolar", make_paired_bipolar_samples(train_rows), make_paired_bipolar_samples(val_rows),
                  "paired_audio", args.prompt_negative, args.prompt_positive)

    elif args.system == "unpaired_bipolar":
        train_one(args, "bipolar", make_unpaired_bipolar_samples(train_rows), make_unpaired_bipolar_samples(val_rows),
                  "prompt", args.prompt_negative, args.prompt_positive)

    elif args.system == "paired_dual":
        # Two genuinely independent LoRAs: each call creates a fresh editor and
        # fresh adapter weights.  They share only the on-disk latent cache.
        train_one(args, "negative_to_neutral",
                  make_paired_axis_samples(train_rows, "negative", "neutral"),
                  make_paired_axis_samples(val_rows, "negative", "neutral"),
                  "paired_audio", args.prompt_negative, args.prompt_neutral)
        train_one(args, "neutral_to_positive",
                  make_paired_axis_samples(train_rows, "neutral", "positive"),
                  make_paired_axis_samples(val_rows, "neutral", "positive"),
                  "paired_audio", args.prompt_neutral, args.prompt_positive)


if __name__ == "__main__":
    main()
