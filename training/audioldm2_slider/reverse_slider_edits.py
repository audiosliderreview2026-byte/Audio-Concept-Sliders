#!/usr/bin/env python3
"""Reverse existing slider edits and compare them with their matched originals."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ALPHA_SUFFIX = re.compile(
    r"(?P<source>.+?)(?:__edit_\d+__alpha_|_)(?P<sign>[pm])"
    r"(?P<whole>\d+)[dp](?P<fraction>\d+)$"
)
STIMULUS_PREFIX = "/static/stimulis/"


@dataclass(frozen=True)
class Clip:
    edit: Path
    relative: Path
    original: Path
    alpha: float

    def output(self, root):
        return root / "wav" / self.relative


def stimulus_path(value):
    if not value.startswith(STIMULUS_PREFIX):
        raise ValueError(f"Expected a stimulus path in levels.json, got {value!r}")
    relative = Path(value[len(STIMULUS_PREFIX):])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid stimulus path: {value}")
    return relative


def list_wavs(root):
    return sorted(path for path in root.rglob("*")
                  if path.is_file() and path.suffix.lower() == ".wav")


def plan(args):
    root = args.stimuli_root.resolve(strict=True)
    edit_root = args.edits.resolve(strict=True)
    levels_path = next(
        (base / "levels.json" for base in (edit_root, *edit_root.parents)
         if (base / "levels.json").is_file()),
        None,
    )
    references = {}
    if levels_path is not None:
        levels = json.loads(levels_path.read_text(encoding="utf-8"))
        references = {root / stimulus_path(key): root / stimulus_path(row["reference"])
                      for key, row in levels.items()}

    by_stem = {}
    for folder in args.original_dir:
        for path in list_wavs(folder.resolve(strict=True)):
            by_stem.setdefault(path.stem, set()).add(path)

    clips = []
    for edit in list_wavs(edit_root):
        match = ALPHA_SUFFIX.fullmatch(edit.stem)
        # The study's raw Turchet edit directory also contains an originals directory.
        if "originals" in edit.relative_to(edit_root).parts[:-1]:
            continue
        if match is None:
            raise ValueError(f"Missing signed alpha suffix: {edit}")
        alpha = float(f"{match['whole']}.{match['fraction']}")
        if match["sign"] == "m":
            alpha = -alpha
        original = references.get(edit)
        if original is None:
            candidates = by_stem.get(match["source"], set())
            if len(candidates) != 1:
                raise ValueError(
                    f"{edit}: expected one original in levels.json or --original-dir "
                    f"for {match['source']!r}, found {sorted(map(str, candidates))}"
                )
            original = next(iter(candidates))
        if original == edit or not original.is_file():
            raise ValueError(f"Invalid original for {edit}: {original}")
        clips.append(Clip(edit, edit.relative_to(edit_root), original, alpha))

    if not clips:
        raise ValueError(f"No edits in {edit_root}")
    return clips


def checkpoint_side(alpha, opposite_slider):
    sign = -alpha if opposite_slider else alpha
    return "negative" if sign < 0 else "positive"


def atomic_write(destination, write):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix,
                            delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_config(output, config):
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    path = output / "render_config.json"
    with (output / ".config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Render settings changed. Use a fresh output directory: {output}")
        else:
            atomic_write(path, lambda tmp: tmp.write_text(
                json.dumps(config, indent=2) + "\n", encoding="utf-8"
            ))


def render(args, clips):
    import math
    import soundfile as sf
    import torch

    from audioldm2_slider.generate_all_regime_rank_edits import (
        AudioLDM2Editor, EditorConfig, LoRAConfig, LoRASliderTrainer, TrainerConfig,
        extract_lora_state, latest_lora_checkpoint, reverse_from_zT,
    )
    from audioldm2_slider.lora import set_all_lora_multipliers

    rank_dir = args.experiments_root or Path(".")
    rank_dir = rank_dir / "unpaired_two_sliders" / f"rank{args.rank}"
    checkpoints = {
        "negative": args.negative_checkpoint or latest_lora_checkpoint(rank_dir / "tranquil_neutral"),
        "positive": args.positive_checkpoint or latest_lora_checkpoint(rank_dir / "neutral_maniacal"),
    }
    checkpoints = {side: str(path.resolve(strict=True)) for side, path in checkpoints.items()}
    model_path = str(args.model_path.resolve(strict=True))
    config = {
        "edits": str(args.edits.resolve()), "stimuli_root": str(args.stimuli_root.resolve()),
        "model_path": model_path, "checkpoints": checkpoints, "rank": args.rank,
        "steps": args.steps, "seconds": args.seconds, "cfg_scale": args.cfg_scale,
        "invert_prompt": args.invert_prompt, "edit_prompt": args.edit_prompt,
        "max_new_tokens": args.max_new_tokens, "lora_alpha": args.lora_alpha,
        "seed": args.seed, "opposite_slider": args.opposite_slider,
        "wav_subtype": "FLOAT",
    }
    save_config(args.output, config)
    shard = clips[args.shard_index::args.num_shards]
    pending = [clip for clip in shard if not clip.output(args.output).is_file()]
    print(f"Shard {args.shard_index}: {len(pending)} remaining of {len(shard)}", flush=True)
    if not pending:
        return

    print(json.dumps(config, indent=2), flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"CUDA smoke test: {torch.ones(1, device='cuda').sum().item()}", flush=True)
    editor = AudioLDM2Editor(EditorConfig(
        model_path=model_path, device="cuda", target_audio_length_s=args.seconds,
        steps=args.steps, max_new_tokens=args.max_new_tokens,
    ))
    editor.inject_lora(LoRAConfig(rank=args.rank, alpha=args.lora_alpha, dropout=0.0))
    editor.pipe.unet.eval()
    trainer = LoRASliderTrainer(editor, TrainerConfig(
        training_regime="prompt", prompt_target="", prompt_neutral=args.invert_prompt,
        prompt_positive="maniacal footsteps", prompt_negative="tranquil footsteps",
        train_audio_length_s=args.seconds, train_cfg_scale=args.cfg_scale,
        train_steps=args.steps, train_max_new_tokens=args.max_new_tokens,
        seed=args.seed, num_epochs=1,
    ))
    params = {name: param for name, param in editor.pipe.unet.named_parameters()
              if "lora_A" in name or "lora_B" in name}
    states = {side: extract_lora_state(Path(path)) for side, path in checkpoints.items()}
    for side, state in states.items():
        if not params or state.keys() != params.keys() or any(
            state[name].shape != param.shape for name, param in params.items()
        ):
            raise ValueError(f"LoRA keys or shapes do not match: {checkpoints[side]}")

    pending.sort(key=lambda clip: checkpoint_side(clip.alpha, args.opposite_slider))
    active_side = None
    for index, clip in enumerate(pending, 1):
        side = checkpoint_side(clip.alpha, args.opposite_slider)
        print(f"[{index}/{len(pending)}] {clip.relative}: {-clip.alpha:+g} ({side})", flush=True)
        # Sampling the VAE posterior is stochastic. Keep the seed stable across shards and retries.
        digest = hashlib.sha256(clip.relative.as_posix().encode()).digest()
        torch.manual_seed((args.seed + int.from_bytes(digest[:8], "big")) % (2**63))
        with torch.inference_mode():
            if side != active_side:
                for name, param in params.items():
                    param.copy_(states[side][name])
                active_side = side
            set_all_lora_multipliers(editor.pipe.unet, 0.0)
            encoded = editor.encode_and_invert_audio(str(clip.edit), args.invert_prompt)
            z0 = reverse_from_zT(trainer, encoded["zT"], args.edit_prompt, -clip.alpha)
            wav = editor.decode_latents(z0, wav_len=encoded["wav_len"])
        if not math.isfinite(float(abs(wav).max())):
            raise ValueError(f"Non-finite reverse audio for {clip.edit}")
        atomic_write(clip.output(args.output),
                     lambda path: sf.write(path, wav, encoded["sr"], subtype="FLOAT"))


def score(args, clips):
    config = json.loads((args.output / "render_config.json").read_text(encoding="utf-8"))
    for attr in ("edits", "stimuli_root"):
        if str(getattr(args, attr).resolve()) != config[attr]:
            raise ValueError(f"Scoring {attr} differs from render_config.json")
    missing = [clip.relative for clip in clips if not clip.output(args.output).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing reverse WAVs, first: {missing[0]}")

    import librosa
    import pandas as pd
    import soundfile as sf
    import torch
    from transformers import ClapFeatureExtractor, ClapModel

    extractor = ClapFeatureExtractor.from_pretrained(args.clap_model, local_files_only=True)
    model = ClapModel.from_pretrained(args.clap_model, local_files_only=True).to(args.device).eval()
    target_sr = extractor.sampling_rate
    seconds = config["seconds"]
    paths = sorted({path for clip in clips
                    for path in (clip.original, clip.edit, clip.output(args.output))})
    embeddings = {}
    for start in range(0, len(paths), args.batch_size):
        batch = paths[start:start + args.batch_size]
        audio = []
        for path in batch:
            with sf.SoundFile(path) as source:
                sr = source.samplerate
                wav = source.read(frames=round(sr * seconds), dtype="float32", always_2d=True)
            if not len(wav):
                raise ValueError(f"Empty audio: {path}")
            wav = wav.mean(axis=1)
            if sr != target_sr:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            audio.append(wav[:round(target_sr * seconds)])
        inputs = extractor(audio, sampling_rate=target_sr, return_tensors="pt")
        with torch.inference_mode():
            features = model.get_audio_features(**inputs.to(args.device))
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            normalized = torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
        embeddings.update(zip(batch, normalized))
        print(f"CLAP embeddings: {min(start + len(batch), len(paths))}/{len(paths)}", flush=True)

    rows = []
    for clip in clips:
        reverse = clip.output(args.output)
        original_emb, edit_emb, reverse_emb = (embeddings[path]
                                               for path in (clip.original, clip.edit, reverse))
        before = float(original_emb @ edit_emb)
        after = float(original_emb @ reverse_emb)
        side = checkpoint_side(clip.alpha, config["opposite_slider"])
        rows.append({
            "edit_file": clip.relative.as_posix(),
            "original_file": str(clip.original),
            "reverse_file": str(reverse),
            "alpha": clip.alpha,
            "reverse_alpha": -clip.alpha,
            "reverse_checkpoint": config["checkpoints"][side],
            "cosine_original_edit": before,
            "cosine_original_reverse": after,
            "cosine_edit_reverse": float(edit_emb @ reverse_emb),
            "cosine_recovery": after - before,
            "clap_model": args.clap_model,
        })
    destination = args.output / "reverse_similarity.csv"
    dataframe = pd.DataFrame(rows)
    atomic_write(destination, lambda path: dataframe.to_csv(path, index=False))
    print(f"Saved {len(dataframe)} rows to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "render", "score"))
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--stimuli-root", type=Path, required=True)
    parser.add_argument("--original-dir", type=Path, action="append", default=[],
                        help="Search this directory for exact source stems if levels.json has no match.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Process the first N edits before sharding.")
    parser.add_argument("--pending-list", type=Path,
                        help="Frozen newline-delimited list of edit paths relative to --edits, for render sharding.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--experiments-root", type=Path)
    parser.add_argument("--negative-checkpoint", type=Path)
    parser.add_argument("--positive-checkpoint", type=Path)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--invert-prompt", default="footsteps")
    parser.add_argument("--edit-prompt", default="footsteps")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--opposite-slider", action="store_true",
                        help="Choose the checkpoint by the reverse alpha instead of the forward alpha.")
    parser.add_argument("--clap-model", default="laion/clap-htsat-unfused")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda", help="Device used for CLAP scoring.")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if args.mode != "plan":
        if args.output is None:
            parser.error("--output is required for render and score")
        args.output = args.output.resolve()
        if args.output.is_relative_to(args.edits.resolve()):
            parser.error("--output must be outside --edits")
    if args.mode == "render":
        if args.model_path is None:
            parser.error("--model-path is required for render")
        if args.experiments_root is None and not (args.negative_checkpoint and args.positive_checkpoint):
            parser.error("provide --experiments-root or both checkpoint paths")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    clips = plan(args)[:args.limit]
    if args.pending_list is not None:
        if args.mode != "render" or args.limit is not None:
            parser.error("--pending-list is for render and cannot be combined with --limit")
        wanted = args.pending_list.read_text(encoding="utf-8").splitlines()
        by_path = {clip.relative.as_posix(): clip for clip in clips}
        if len(wanted) != len(set(wanted)) or any(path not in by_path for path in wanted):
            parser.error("--pending-list contains duplicate or unknown edit paths")
        clips = [by_path[path] for path in wanted]
    if args.mode == "plan":
        for clip in clips[:10]:
            print(f"{clip.relative}  {clip.alpha:+g} -> {-clip.alpha:+g}  {clip.original}")
        print(f"Matched {len(clips)} edits to {len({clip.original for clip in clips})} originals")
    elif args.mode == "render":
        render(args, clips)
    else:
        score(args, clips)


if __name__ == "__main__":
    main()
