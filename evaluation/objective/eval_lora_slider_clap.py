#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List, Dict

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import inspect

from audioldm2_slider.trainer import TrainerConfig

print(inspect.getfile(TrainerConfig))

print(TrainerConfig.__annotations__.keys())

# ============================================================
# ARGS
# ============================================================
ANGRY_WORDS = [
    "angry",
    "aggressive",
    "furious",
    "hostile",
    "irritated",
    "violent",
    "rage",
    "mad",
    "annoyed",
    "tense",
]

CALM_WORDS = [
    "calm",
    "tender",
    "peaceful",
    "relaxed",
    "gentle",
    "soft",
    "quiet",
    "serene",
    "tranquil",
    "soothing",
]



def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--project_root", default=".")
    p.add_argument("--model_path", required=True)
    p.add_argument("--lora_path", required=True)
    p.add_argument("--lora_rank", type=int, required=True)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    p.add_argument("--audio_dir", required=True)
    p.add_argument("--audio_glob", default="*.wav")
    p.add_argument("--max_audios", type=int, default=None)

    p.add_argument("--turchet_root", required=True)
    p.add_argument("--turchet_audio_glob", default="*.wav")
    p.add_argument("--turchet_csv_name", default=None)
    p.add_argument("--max_turchet_audios", type=int, default=None)


    p.add_argument("--neutral_text", default="footsteps")

    p.add_argument("--output_dir", default="slider_clap_eval_with_turchet")
    p.add_argument("--overwrite_audio", action="store_true")

    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--train_cfg_scale", type=float, default=3.5)
    p.add_argument("--invert_prompt", default="")

    p.add_argument("--strength_min", type=float, default=-5.0)
    p.add_argument("--strength_max", type=float, default=5.0)
    p.add_argument("--num_strengths", type=int, default=21)
    p.add_argument("--strengths", nargs="+", type=float, default=None)

    p.add_argument("--target_prompt", default="a version of this sound that preserves its rhythm, timing, and overall structure")
    p.add_argument("--positive_prompt", default="this sound as angry footsteps, preserving its rhythm, timing, and overall structure")
    p.add_argument("--negative_prompt", default="this sound as calm footsteps, preserving its rhythm, timing, and overall structure")

    p.add_argument("--clap_model_path", default="laion/clap-htsat-unfused")
    p.add_argument("--clap_local_files_only", action="store_true")
    p.add_argument("--clap_batch_size", type=int, default=8)

    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)

    return p.parse_args()


# ============================================================
# UTILS
# ============================================================

def safe_float_tag(x: float) -> str:
    return f"{x:+.3f}".replace("+", "p").replace("-", "m").replace(".", "p")


def sanitize_stem(stem: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", stem)


def list_audio_files(root: Path, glob: str, max_files=None) -> List[Path]:
    files = sorted(root.rglob(glob))
    files = [p for p in files if p.suffix.lower() in {".wav", ".flac", ".mp3"}]
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No audio files found in {root} with glob {glob}")
    return files


def load_lora_checkpoint_into_unet(unet, checkpoint_path: Path, LoRALinear, strict=True):
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    lora_keys = [k for k in state if k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")]
    if not lora_keys:
        missing, unexpected = unet.load_state_dict(state, strict=False)
        return {"mode": "unet_state_dict", "num_loaded": len(state), "missing": list(missing), "unexpected": list(unexpected)}

    modules = dict(unet.named_modules())
    num_loaded = 0
    missing = []
    wrong_shape = []

    for key in lora_keys:
        if key.endswith(".lora_A.weight"):
            module_name = key[:-len(".lora_A.weight")]
            sub_name = "lora_A"
        else:
            module_name = key[:-len(".lora_B.weight")]
            sub_name = "lora_B"

        module = modules.get(module_name)
        if module is None or not isinstance(module, LoRALinear):
            missing.append(key)
            continue

        target = getattr(module, sub_name).weight
        value = state[key]

        if tuple(target.shape) != tuple(value.shape):
            wrong_shape.append((key, tuple(value.shape), tuple(target.shape)))
            continue

        target.data.copy_(value.to(device=target.device, dtype=target.dtype))
        num_loaded += 1

    if strict and (missing or wrong_shape):
        raise RuntimeError(f"LoRA load issue: loaded={num_loaded}, missing={len(missing)}, wrong_shape={len(wrong_shape)}")

    return {"mode": "exported_lora", "num_loaded": num_loaded, "missing": missing, "wrong_shape": wrong_shape}


# ============================================================
# ANEW WORD SELECTION
# ============================================================

def load_anew_words(args):
    anew = pd.read_csv(args.anew_csv)

    word_col = args.anew_word_col
    val_col = args.anew_valence_col
    aro_col = args.anew_arousal_col

    anew[word_col] = anew[word_col].astype(str).str.lower()

    def closest_words(seed_words, n):
        seeds = anew[anew[word_col].isin(seed_words)]
        if len(seeds) == 0:
            raise ValueError(f"None of seed words {seed_words} found in ANEW.")

        target = seeds[[val_col, aro_col]].mean().to_numpy(dtype=float)

        tmp = anew.copy()
        xy = tmp[[val_col, aro_col]].to_numpy(dtype=float)
        tmp["dist"] = np.sqrt(((xy - target[None, :]) ** 2).sum(axis=1))
        tmp = tmp.sort_values("dist")

        return tmp[word_col].head(n).tolist(), target

    angry_words, angry_target = closest_words(["angry", "aggressive"], args.n_emotion_words)
    calm_words, calm_target = closest_words(["calm", "tender"], args.n_emotion_words)

    print("Angry-like ANEW words:", angry_words)
    print("Calm-like ANEW words:", calm_words)
    print("Neutral text:", args.neutral_text)

    return {
        "angry": angry_words,
        "calm": calm_words,
        "neutral": [args.neutral_text],
        "angry_target_valence_arousal": angry_target.tolist(),
        "calm_target_valence_arousal": calm_target.tolist(),
    }

def load_wordsets(args):

    wordsets = {

        "angry": ANGRY_WORDS,

        "calm": CALM_WORDS,

        "neutral": [args.neutral_text],

    }

    print("Angry-like words:", wordsets["angry"])

    print("Calm-like words:", wordsets["calm"])

    print("Neutral text:", wordsets["neutral"])

    return wordsets


# ============================================================
# CLAP
# ============================================================

class TransformersCLAPScorer:
    def __init__(self, model_path, device, local_files_only=False):
        from transformers import ClapModel, ClapProcessor
        self.device = torch.device(device)
        self.processor = ClapProcessor.from_pretrained(model_path, local_files_only=local_files_only)
        self.model = ClapModel.from_pretrained(model_path, local_files_only=local_files_only).to(self.device)
        self.model.eval()
        self.target_sr = int(self.processor.feature_extractor.sampling_rate)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model.get_text_features(**inputs)
        return F.normalize(emb.float(), dim=-1)

    @torch.no_grad()
    def encode_audio_files(self, paths: List[Path]) -> torch.Tensor:
        audios = []
        for p in paths:
            wav, sr = sf.read(str(p), always_2d=False)
            if getattr(wav, "ndim", 1) == 2:
                wav = wav.mean(axis=1)
            wav = wav.astype(np.float32)
            peak = np.max(np.abs(wav)) if wav.size else 0.0
            if peak > 1.0:
                wav = wav / peak
            if sr != self.target_sr:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=self.target_sr)
            audios.append(wav)

        inputs = self.processor(audios=audios, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model.get_audio_features(**inputs)
        return F.normalize(emb.float(), dim=-1)

    def score_audio_files_against_wordsets(self, paths: List[Path], wordsets: Dict[str, List[str]], batch_size: int):
        all_words = []
        slices = {}

        start = 0
        for name, words in wordsets.items():
            all_words.extend(words)
            slices[name] = slice(start, start + len(words))
            start += len(words)

        text_embeds = self.encode_texts(all_words)

        rows = []
        for i in tqdm(range(0, len(paths), batch_size), desc="CLAP audio batches"):
            batch = paths[i:i + batch_size]
            audio_emb = self.encode_audio_files(batch)
            sims = audio_emb @ text_embeds.T

            for j, path in enumerate(batch):
                row = {"path": str(path)}
                for name, sl in slices.items():
                    row[f"clap_{name}"] = float(sims[j, sl].mean().cpu())
                rows.append(row)

        return pd.DataFrame(rows)


# ============================================================
# TURCHET BASELINE
# ============================================================

def find_csv_for_emotion_dir(emotion_dir: Path, csv_name=None):
    if csv_name is not None:
        p = emotion_dir / csv_name
        if p.exists():
            return p
        raise FileNotFoundError(p)

    csvs = sorted(emotion_dir.glob("*.csv"))
    csvs = [p for p in csvs if "summary" not in p.name.lower()]
    if not csvs:
        return None
    return csvs[0]


def load_turchet_manifest(args):
    root = Path(args.turchet_root)
    rows = []

    for wav_path in sorted(root.rglob(args.turchet_audio_glob)):
        if wav_path.suffix.lower() not in {".wav", ".flac", ".mp3"}:
            continue

        parts = wav_path.relative_to(root).parts
        if len(parts) < 4:
            continue

        shoe, material, emotion = parts[0], parts[1], parts[2]
        if emotion not in {"aggressive", "tender"}:
            continue

        emotion_dir = root / shoe / material / emotion
        csv_path = find_csv_for_emotion_dir(emotion_dir, args.turchet_csv_name)
        if csv_path is None:
            continue

        df = pd.read_csv(csv_path)

        # Try filename match first.
        match = None
        for col in ["wav_path", "scaled_wav_path", "audio_path", "path", "filename"]:
            if col in df.columns:
                tmp = df[df[col].astype(str).map(lambda x: Path(x).name) == wav_path.name]
                if len(tmp) > 0:
                    match = tmp.iloc[0]
                    break

        # Fallback: use numeric index from filename if possible.
        if match is None:
            nums = re.findall(r"(\d+)", wav_path.stem)
            if nums and "index" in df.columns:
                idx = int(nums[-1])
                tmp = df[df["index"].astype(int) == idx]
                if len(tmp) > 0:
                    match = tmp.iloc[0]

        if match is None:
            continue

        if "aggressive_estimate" not in match or "tender_estimate" not in match:
            raise ValueError(
                f"{csv_path} must contain aggressive_estimate and tender_estimate. "
                "Run the emotion-estimate enrichment cell first."
            )

        p_aggr = float(match["aggressive_estimate"])
        p_tend = float(match["tender_estimate"])
        eps = 1e-8

        # Main Turchet axis:
        # log odds > 0 means aggressive-like; < 0 means tender-like.
        turchet_axis = np.log10((p_aggr + eps) / (p_tend + eps))

        rows.append({
            "turchet_path": str(wav_path),
            "shoe": shoe,
            "material": material,
            "source_emotion": emotion,
            "aggressive_estimate": p_aggr,
            "tender_estimate": p_tend,
            "turchet_axis": float(turchet_axis),
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        raise RuntimeError("No Turchet files matched. Check folder structure and CSV estimate columns.")

    if args.max_turchet_audios is not None:
        out = out.sort_values("turchet_axis").iloc[:args.max_turchet_audios].copy()

    return out


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    from audioldm2_slider.editor import AudioLDM2Editor, EditorConfig
    from audioldm2_slider.trainer import LoRASliderTrainer, TrainerConfig
    from audioldm2_slider.lora import LoRAConfig, LoRALinear
    from audioldm2_slider.utils import decode_latents_to_audio, save_wav

    output_dir = Path(args.output_dir)
    edited_dir = output_dir / "edited_wavs"
    output_dir.mkdir(parents=True, exist_ok=True)
    edited_dir.mkdir(parents=True, exist_ok=True)

    audio_files = list_audio_files(Path(args.audio_dir), args.audio_glob, args.max_audios)
    strengths = args.strengths if args.strengths is not None else np.linspace(args.strength_min, args.strength_max, args.num_strengths)
    strengths = [float(s) for s in strengths]

    wordsets = load_wordsets(args)

    with open(output_dir / "wordsets.json", "w", encoding="utf-8") as f:
        json.dump(wordsets, f, indent=2)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    # ---------------------------
    # Load model + LoRA
    # ---------------------------
    editor_cfg = EditorConfig(
        model_path=args.model_path,
        device=args.device,
        target_audio_length_s=args.target_audio_length_s,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
    )
    editor = AudioLDM2Editor(editor_cfg)

    lora_cfg = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_keywords=["to_q", "to_k", "to_v", "to_out.0"],
    )
    editor.inject_lora(lora_cfg, verbose=True)

    info = load_lora_checkpoint_into_unet(editor.pipe.unet, Path(args.lora_path), LoRALinear, strict=True)
    print("LoRA load:", info)

    trainer_cfg = TrainerConfig(
        training_regime="prompt",
        prompt_target=args.target_prompt,
        prompt_neutral=args.target_prompt,
        prompt_piano=args.positive_prompt,
        prompt_guitar=args.negative_prompt,
        train_audio_length_s=args.target_audio_length_s,
        train_cfg_scale=args.train_cfg_scale,
        train_steps=args.steps,
        train_max_new_tokens=args.max_new_tokens,
        num_epochs=1,
    )
    trainer = LoRASliderTrainer(editor, trainer_cfg)

    for module in [
        editor.pipe.unet,
        editor.pipe.vae,
        editor.pipe.text_encoder,
        editor.pipe.text_encoder_2,
        editor.pipe.projection_model,
        editor.pipe.language_model,
    ]:
        module.to(editor.device, dtype=torch.float32)
    editor.pipe.unet.eval()

    # ---------------------------
    # Generate/cache LoRA edits
    # ---------------------------
    rows = []
    edited_paths = []

    for audio_path in tqdm(audio_files, desc="Source audios"):
        stem = sanitize_stem(audio_path.stem)
        h = hashlib.sha1(str(audio_path.resolve()).encode("utf-8")).hexdigest()[:10]
        source_out_dir = edited_dir / f"{stem}_{h}"
        source_out_dir.mkdir(parents=True, exist_ok=True)

        expected = [source_out_dir / f"{stem}_strength_{safe_float_tag(s)}.wav" for s in strengths]
        need = args.overwrite_audio or any(not p.exists() for p in expected)

        encoded = None
        zT = None
        wav_len = None
        sr = None

        if need:
            encoded = editor.encode_and_invert_audio(str(audio_path), invert_prompt=args.invert_prompt)
            zT = encoded["zT"].to(editor.device, dtype=torch.float32)
            wav_len = int(encoded["wav_len"])
            sr = int(encoded["sr"])

        for s, out_path in zip(strengths, expected):
            if need and (args.overwrite_audio or not out_path.exists()):
                with torch.no_grad():
                    z0_edit = trainer.forward_edit_latent(
                        zT,
                        direction=+1,              # important: signed multiplier carries direction
                        lora_multiplier=float(s),
                    )
                    wav_edit = decode_latents_to_audio(editor.pipe, z0_edit, wav_len=wav_len)

                save_wav(out_path, wav_edit, sr)
                del z0_edit, wav_edit
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            rows.append({
                "source_path": str(audio_path),
                "edited_path": str(out_path),
                "source_stem": stem,
                "strength": float(s),
            })
            edited_paths.append(out_path)

        del encoded, zT
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lora_manifest = pd.DataFrame(rows)
    lora_manifest.to_csv(output_dir / "edited_manifest.csv", index=False)

    # ---------------------------
    # Load CLAP and score LoRA
    # ---------------------------
    clap_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    clap = TransformersCLAPScorer(args.clap_model_path, clap_device, args.clap_local_files_only)

    lora_scores = clap.score_audio_files_against_wordsets(
        edited_paths,
        {
            "angry_words": wordsets["angry"],
            "calm_words": wordsets["calm"],
            "neutral": wordsets["neutral"],
        },
        batch_size=args.clap_batch_size,
    )

    lora_df = lora_manifest.merge(
        lora_scores.rename(columns={"path": "edited_path"}),
        on="edited_path",
        how="left",
    )
    lora_df.to_csv(output_dir / "clap_scores_lora_per_file.csv", index=False)

    lora_grouped = lora_df.groupby("strength", as_index=False).agg(
        n=("edited_path", "count"),
        angry_mean=("clap_angry_words", "mean"),
        angry_sem=("clap_angry_words", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        calm_mean=("clap_calm_words", "mean"),
        calm_sem=("clap_calm_words", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        neutral_mean=("clap_neutral", "mean"),
        neutral_sem=("clap_neutral", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    ).sort_values("strength")
    lora_grouped.to_csv(output_dir / "clap_scores_lora_by_strength.csv", index=False)

    # ---------------------------
    # Turchet baseline scoring
    # ---------------------------
    turchet_manifest = load_turchet_manifest(args)
    turchet_manifest.to_csv(output_dir / "turchet_manifest.csv", index=False)

    turchet_paths = [Path(p) for p in turchet_manifest["turchet_path"]]
    turchet_scores = clap.score_audio_files_against_wordsets(
        turchet_paths,
        {
            "angry_words": wordsets["angry"],
            "calm_words": wordsets["calm"],
            "neutral": wordsets["neutral"],
        },
        batch_size=args.clap_batch_size,
    )

    turchet_df = turchet_manifest.merge(
        turchet_scores.rename(columns={"path": "turchet_path"}),
        on="turchet_path",
        how="left",
    )
    turchet_df.to_csv(output_dir / "clap_scores_turchet_per_file.csv", index=False)

    # Bin Turchet axis for readable curves.
    turchet_df["turchet_bin"] = pd.qcut(turchet_df["turchet_axis"], q=21, duplicates="drop")

    turchet_grouped = turchet_df.groupby("turchet_bin", observed=True).agg(
        n=("turchet_path", "count"),
        turchet_axis=("turchet_axis", "median"),
        angry_mean=("clap_angry_words", "mean"),
        angry_sem=("clap_angry_words", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        calm_mean=("clap_calm_words", "mean"),
        calm_sem=("clap_calm_words", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        neutral_mean=("clap_neutral", "mean"),
        neutral_sem=("clap_neutral", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    ).reset_index().sort_values("turchet_axis")
    turchet_grouped.to_csv(output_dir / "clap_scores_turchet_by_axis.csv", index=False)

    # ---------------------------
    # Plot three figures
    # ---------------------------
    plot_specs = [
        ("angry", "Angry-like ANEW words", "CLAP similarity to angry-like words"),
        ("calm", "Calm-like ANEW words", "CLAP similarity to calm-like words"),
        ("neutral", "Footsteps", "CLAP similarity to neutral footstep word"),
    ]

    for key, title_label, ylabel in plot_specs:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax_top = ax.twiny()
    
        lora_color = "tab:blue"
        turchet_color = "tab:orange"
    
        xs = lora_grouped["strength"].to_numpy()
        ys = lora_grouped[f"{key}_mean"].to_numpy()
        sem = lora_grouped[f"{key}_sem"].fillna(0).to_numpy()
    
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            color=lora_color,
            label="LoRA slider",
        )
        ax.fill_between(
            xs,
            ys - sem,
            ys + sem,
            color=lora_color,
            alpha=0.18,
        )
        ax.axvline(
            0.0,
            linestyle="--",
            linewidth=1,
            color="black",
            alpha=0.5,
        )
    
        xt = turchet_grouped["turchet_axis"].to_numpy()
        yt = turchet_grouped[f"{key}_mean"].to_numpy()
        semt = turchet_grouped[f"{key}_sem"].fillna(0).to_numpy()
    
        ax_top.plot(
            xt,
            yt,
            marker="s",
            linewidth=2.2,
            linestyle="--",
            color=turchet_color,
            label="Turchet baseline",
        )
        ax_top.fill_between(
            xt,
            yt - semt,
            yt + semt,
            color=turchet_color,
            alpha=0.12,
        )
    
        ax.set_xlabel(r"LoRA slider strength $\alpha$")
        ax_top.set_xlabel(
            r"Turchet aggressive-vs-tender log$_{10}$ likelihood ratio"
        )
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_label}: LoRA slider vs Turchet baseline")
        ax.grid(True, alpha=0.3)
    
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_top.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best")
    
        fig.tight_layout()
        fig.savefig(output_dir / f"clap_{key}_lora_vs_turchet.png", dpi=250)
        fig.savefig(output_dir / f"clap_{key}_lora_vs_turchet.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()