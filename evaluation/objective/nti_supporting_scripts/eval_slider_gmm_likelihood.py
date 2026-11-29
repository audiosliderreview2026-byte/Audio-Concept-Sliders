#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate a LoRA slider by scoring edited outputs under a pre-trained "
            "CLAP+PCA+GMM AudioCaps likelihood model."
        )
    )

    # Project / model
    p.add_argument("--project_root", required=True, help="Path to audioldm2_slider_project root, added to sys.path.")
    p.add_argument("--model_path", required=True, help="Local AudioLDM2 model path.")
    p.add_argument("--lora_path", required=True, help="Path to LoRA checkpoint .pt.")
    p.add_argument("--lora_rank", type=int, required=True)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # GMM model
    p.add_argument("--pca_path", required=True, help="Path to saved PCA pickle.")
    p.add_argument("--gmm_path", required=True, help="Path to saved GMM pickle.")
    p.add_argument("--clap_model_path", required=True, help="Local CLAP checkpoint path.")
    p.add_argument("--clap_local_files_only", action="store_true")

    # Data
    p.add_argument("--audio_dir", required=True, help="Folder with source audios to edit.")
    p.add_argument("--audiocaps_test_dir", required=True, help="Folder with AudioCaps test/eval audios for baseline.")
    p.add_argument("--extensions", nargs="+", default=[".wav", ".flac", ".mp3"])
    p.add_argument("--max_source_files", type=int, default=10)
    p.add_argument("--max_baseline_files", type=int, default=None)

    # Slider eval
    p.add_argument("--strength_min", type=float, default=-5.0)
    p.add_argument("--strength_max", type=float, default=5.0)
    p.add_argument("--num_strengths", type=int, default=20)
    p.add_argument("--strengths", nargs="+", type=float, default=None, help="Explicit strengths. Overrides min/max/num.")
    p.add_argument("--direction", type=int, default=1, choices=[-1, 1], help="Base direction sent to forward_edit_latent.")

    # AudioLDM2 / training-compatible config
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--train_cfg_scale", type=float, default=3.5)
    p.add_argument("--target_audio_length_s", type=float, default=10.0)
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--invert_prompt", default="")

    # Prompts used by TrainerConfig / branch code. They may be ignored depending on trainer implementation,
    # but keeping them makes this script compatible with your training/eval stack.
    p.add_argument("--prompt_target", default="")
    p.add_argument("--prompt_neutral", default="")
    p.add_argument("--prompt_piano", default="")
    p.add_argument("--prompt_guitar", default="")

    # Output / caching
    p.add_argument("--output_dir", required=True)
    p.add_argument("--edited_subdir", default="edited_wavs")
    p.add_argument("--overwrite_audio", action="store_true")
    p.add_argument("--overwrite_scores", action="store_true")

    # Optional per-input Null-Text Inversion (NTI)
    p.add_argument("--use_nti", action="store_true", help="Optimize/load per-input null-text embeddings before slider inference.")
    p.add_argument("--nti_cache_dir", default=None, help="Directory for per-input NTI cache. Defaults to TrainerConfig convention.")
    p.add_argument("--nti_inner_steps", type=int, default=5)
    p.add_argument("--nti_lr", type=float, default=1e-2)
    p.add_argument("--nti_prompt", default="")
    p.add_argument("--nti_optimize", choices=["pu", "gu", "both"], default="gu")
    p.add_argument("--nti_overwrite", action="store_true")

    # Runtime
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--clap_device", default=None, help="Defaults to --device.")
    p.add_argument("--clap_batch_size", type=int, default=16)

    return p.parse_args()


def list_audio_files(audio_dir: Path, extensions: List[str], max_files: int | None = None) -> List[Path]:
    exts = {e.lower() for e in extensions}
    files = sorted([p for p in audio_dir.rglob("*") if p.suffix.lower() in exts])
    if max_files is not None:
        files = files[:max_files]
    return files


def safe_stem(path: Path) -> str:
    h = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return f"{path.stem}_{h}"


def load_mono_fixed(path: Path, target_sr: int, duration_s: float) -> np.ndarray:
    wav, sr = sf.read(str(path), always_2d=False)
    if getattr(wav, "ndim", 1) == 2:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    n = int(round(duration_s * target_sr))
    if len(wav) < n:
        wav = np.pad(wav, (0, n - len(wav)))
    else:
        wav = wav[:n]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav.astype(np.float32)


class ClapGMMScorer:
    def __init__(self, clap_model_path: str, pca_path: str, gmm_path: str, device: str, local_files_only: bool):
        self.device = device
        self.processor = ClapProcessor.from_pretrained(clap_model_path, local_files_only=local_files_only)
        self.model = ClapModel.from_pretrained(clap_model_path, local_files_only=local_files_only).to(device)
        self.model.eval()
        with open(pca_path, "rb") as f:
            self.pca = pickle.load(f)
        with open(gmm_path, "rb") as f:
            self.gmm = pickle.load(f)
        self.target_sr = int(self.processor.feature_extractor.sampling_rate)
        self.pca_dim = int(getattr(self.pca, "n_components_", getattr(self.pca, "n_components", -1)))

    def _load_for_clap(self, path: Path) -> np.ndarray:
        wav, sr = sf.read(str(path), always_2d=False)
        if getattr(wav, "ndim", 1) == 2:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if wav.size == 0:
            raise ValueError(f"Empty audio: {path}")
        peak = float(np.max(np.abs(wav)))
        if peak > 1.0:
            wav = wav / peak
        if sr != self.target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.target_sr)
        return wav.astype(np.float32)

    @torch.no_grad()
    def embed_files(self, paths: List[Path], batch_size: int = 16) -> Tuple[np.ndarray, List[Path]]:
        all_embs = []
        kept = []
        for start in tqdm(range(0, len(paths), batch_size), desc="CLAP+GMM batches"):
            batch_paths = paths[start:start + batch_size]
            audios, valid = [], []
            for path in batch_paths:
                try:
                    audios.append(self._load_for_clap(path))
                    valid.append(path)
                except Exception as e:
                    print(f"[WARN] skipping {path}: {e}")
            if not audios:
                continue
            inputs = self.processor(audios=audios, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            emb = self.model.get_audio_features(**inputs)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            all_embs.append(emb.cpu().numpy())
            kept.extend(valid)
        if not all_embs:
            return np.empty((0, 0), dtype=np.float32), []
        return np.concatenate(all_embs, axis=0), kept

    def score_files(self, paths: List[Path], batch_size: int = 16) -> pd.DataFrame:
        emb, kept = self.embed_files(paths, batch_size=batch_size)
        if len(kept) == 0:
            return pd.DataFrame(columns=["path", "filename", "log_likelihood", "avg_log_likelihood"])
        z = self.pca.transform(emb)
        ll = self.gmm.score_samples(z)
        return pd.DataFrame({
            "path": [str(p) for p in kept],
            "filename": [p.name for p in kept],
            "log_likelihood": ll,
            "avg_log_likelihood": ll / z.shape[1],
        })


def build_editor_and_trainer(args):
    sys.path.insert(0, str(Path(args.project_root).resolve()))

    from audioldm2_slider import (
        AudioLDM2Editor,
        EditorConfig,
        LoRAConfig,
        TrainerConfig,
        LoRASliderTrainer,
    )

    editor_cfg = EditorConfig(
        model_path=args.model_path,
        device=args.device,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
        target_audio_length_s=args.target_audio_length_s,
    )
    editor = AudioLDM2Editor(editor_cfg)

    lora_cfg = LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
    editor.inject_lora(lora_cfg, verbose=True)

    state_dict = torch.load(args.lora_path, map_location="cpu")
    missing, unexpected = editor.pipe.unet.load_state_dict(state_dict, strict=False)
    print(f"Loaded LoRA: missing={len(missing)}, unexpected={len(unexpected)}")

    trainer_cfg = TrainerConfig(
        dataset_root="",
        train_songs=[],
        val_songs=[],
        prompt_target=args.prompt_target,
        prompt_neutral=args.prompt_neutral,
        prompt_piano=args.prompt_piano,
        prompt_guitar=args.prompt_guitar,
        train_steps=args.steps,
        train_cfg_scale=args.train_cfg_scale,
        identity_loss_weight=0.0,
        pair_loss_weight=1.0,
        separation_loss_weight=1.0,
        separation_margin=0.0,
        num_epochs=1,
        lr_lora=1e-4,
        max_train_pairs=1,
        max_val_pairs=1,
        out_dir=str(Path(args.output_dir)),
        use_null_text_optimization=args.use_nti,
        nti_cache_dir_name=args.nti_cache_dir,
        nti_inner_steps=args.nti_inner_steps,
        nti_lr=args.nti_lr,
        nti_prompt=args.nti_prompt,
        nti_optimize=args.nti_optimize,
        nti_overwrite=args.nti_overwrite,
    )
    trainer = LoRASliderTrainer(editor, trainer_cfg)

    # Safety against trainer/init logic moving the UNet.
    editor.pipe.unet.to(editor.device, dtype=torch.float32)
    editor.pipe.vae.to(editor.device, dtype=torch.float32)
    editor.pipe.text_encoder.to(editor.device, dtype=torch.float32)
    editor.pipe.text_encoder_2.to(editor.device, dtype=torch.float32)
    editor.pipe.projection_model.to(editor.device, dtype=torch.float32)
    editor.pipe.language_model.to(editor.device, dtype=torch.float32)

    print("editor.device:", editor.device)
    print("UNet device:", next(editor.pipe.unet.parameters()).device)
    return editor, trainer



# -----------------------------------------------------------------------------
# Optional per-input Null-Text Inversion (NTI) helpers
# -----------------------------------------------------------------------------

def forward_edit_latent_with_optional_nti(trainer, zT, direction: int, lora_multiplier: float, null_override=None):
    """Run normal slider inference, or NTI-aware slider inference when null_override is provided."""
    if null_override is None:
        return trainer.forward_edit_latent(zT, direction=direction, lora_multiplier=float(lora_multiplier))

    if getattr(trainer.config, "training_regime", "prompt") == "prompt_free_paired":
        branch = trainer.empty_branch
    else:
        branch = trainer._get_prompt_triplet(direction)["target"]

    x = zT.to(trainer.pipe.device, dtype=torch.float32)
    for i in range(len(trainer.timesteps) - 1):
        t = trainer.timesteps[i]
        eps = trainer._compute_eps_from_branch(
            x,
            t,
            branch,
            lora_multiplier=float(lora_multiplier),
            cfg_scale=trainer.config.train_cfg_scale,
            null_override=null_override,
            timestep_index=i,
        )
        x = trainer.pipe.scheduler.step(eps, t, x, **trainer.extra_step_kwargs).prev_sample
    return x


def prepare_nti_for_encoded_source(args, trainer, source_key: str, encoded: dict):
    """Cache/load NTI for one already-encoded source and return the cached NTI payload."""
    if not getattr(args, "use_nti", False):
        return None

    trainer.latent_cache[source_key] = {
        "wav": None,
        "sr": int(encoded.get("sr", 0)),
        "wav_len": int(encoded["wav_len"]),
        "z0": encoded["z0"].detach().cpu(),
        "zT": encoded["zT"].detach().cpu(),
    }

    sample = {"source_path": source_key}
    print(f"[NTI] preparing source: {source_key}")
    with torch.enable_grad():
        trainer.precompute_null_text_cache(
            [sample],
            cache_dir=getattr(args, "nti_cache_dir", None),
            overwrite=getattr(args, "nti_overwrite", False),
        )
    return trainer.latent_cache[source_key].get("nti", None)


def prepare_nti_for_latents(args, trainer, source_key: str, z0, zT, wav_len: int, sr: int = 0):
    """Cache/load NTI for one source represented by already-computed latents."""
    if not getattr(args, "use_nti", False):
        return None

    trainer.latent_cache[source_key] = {
        "wav": None,
        "sr": int(sr),
        "wav_len": int(wav_len),
        "z0": z0.detach().cpu(),
        "zT": zT.detach().cpu(),
    }

    sample = {"source_path": source_key}
    print(f"[NTI] preparing source: {source_key}")
    with torch.enable_grad():
        trainer.precompute_null_text_cache(
            [sample],
            cache_dir=getattr(args, "nti_cache_dir", None),
            overwrite=getattr(args, "nti_overwrite", False),
        )
    return trainer.latent_cache[source_key].get("nti", None)


def generate_or_reuse_edits(args, editor, trainer, source_files: List[Path], strengths: np.ndarray, edited_dir: Path) -> pd.DataFrame:
    edited_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()

    for src_i, path in enumerate(tqdm(source_files, desc="Source audios")):
        src_tag = safe_stem(path)

        # Invert each source once, then reuse zT for every slider strength.
        encoded = editor.encode_and_invert_audio(str(path), invert_prompt=args.invert_prompt)
        zT = encoded["zT"].to(editor.device, dtype=torch.float32)
        wav_len = int(encoded["wav_len"])
        null_override = prepare_nti_for_encoded_source(args, trainer, str(path), encoded)

        for s in strengths:
            s_float = float(s)
            s_tag = f"{s_float:+.3f}".replace("+", "p").replace("-", "m").replace(".", "d")
            out_path = edited_dir / f"{src_tag}_strength_{s_tag}.wav"

            if out_path.exists() and not args.overwrite_audio:
                rows.append({
                    "source_path": str(path),
                    "source_filename": path.name,
                    "strength": s_float,
                    "edited_path": str(out_path),
                })
                continue

            with torch.no_grad():
                z0_edit = forward_edit_latent_with_optional_nti(
                    trainer,
                    zT,
                    direction=args.direction,
                    lora_multiplier=s_float,
                    null_override=null_override,
                )
                wav_edit = editor.decode_latents(z0_edit, wav_len=wav_len)

            wav_edit = np.asarray(wav_edit, dtype=np.float32)
            if wav_edit.ndim > 1:
                wav_edit = wav_edit.squeeze()
            peak = float(np.max(np.abs(wav_edit))) if wav_edit.size else 0.0
            if peak > 1.0:
                wav_edit = wav_edit / peak

            sf.write(str(out_path), wav_edit, int(editor.pipe.vocoder.config.sampling_rate))
            rows.append({
                "source_path": str(path),
                "source_filename": path.name,
                "strength": s_float,
                "edited_path": str(out_path),
            })

        elapsed = time.time() - t0
        done = src_i + 1
        print(f"[TIME] processed {done}/{len(source_files)} sources | elapsed={elapsed/60:.1f} min | avg/source={elapsed/done:.1f}s")

    return pd.DataFrame(rows)


def plot_curve(df_strength: pd.DataFrame, baseline_mean: float, baseline_std: float, output_dir: Path):
    plt.figure(figsize=(8, 5))
    x = df_strength["strength"].to_numpy()
    y = df_strength["mean_log_likelihood"].to_numpy()
    yerr = df_strength["sem_log_likelihood"].to_numpy()

    plt.plot(x, y, marker="o", label="Edited outputs")
    plt.fill_between(x, y - yerr, y + yerr, alpha=0.2, label="SEM over source clips")
    plt.axhline(baseline_mean, linestyle="--", label="AudioCaps test mean")
    plt.axhspan(baseline_mean - baseline_std, baseline_mean + baseline_std, alpha=0.12, label="AudioCaps test ±1 std")

    plt.xlabel("Slider strength")
    plt.ylabel("GMM log-likelihood in CLAP-PCA space")
    plt.title("AudioCaps GMM likelihood vs slider strength")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "gmm_likelihood_vs_slider_strength.png", dpi=220)
    plt.savefig(output_dir / "gmm_likelihood_vs_slider_strength.pdf")
    plt.close()

    plt.figure(figsize=(8, 5))
    y = df_strength["mean_avg_log_likelihood"].to_numpy()
    yerr = df_strength["sem_avg_log_likelihood"].to_numpy()
    plt.plot(x, y, marker="o", label="Edited outputs")
    plt.fill_between(x, y - yerr, y + yerr, alpha=0.2, label="SEM over source clips")
    plt.xlabel("Slider strength")
    plt.ylabel("Average log-likelihood per PCA dimension")
    plt.title("Normalized AudioCaps GMM likelihood vs slider strength")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "gmm_avg_likelihood_vs_slider_strength.png", dpi=220)
    plt.savefig(output_dir / "gmm_avg_likelihood_vs_slider_strength.pdf")
    plt.close()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    edited_dir = output_dir / args.edited_subdir

    strengths = np.array(args.strengths, dtype=np.float32) if args.strengths is not None else np.linspace(
        args.strength_min, args.strength_max, args.num_strengths, dtype=np.float32
    )

    source_files = list_audio_files(Path(args.audio_dir), args.extensions, args.max_source_files)
    baseline_files = list_audio_files(Path(args.audiocaps_test_dir), args.extensions, args.max_baseline_files)
    print(f"Source files: {len(source_files)}")
    print(f"AudioCaps baseline files: {len(baseline_files)}")
    print("Strengths:", strengths.tolist())

    config = vars(args).copy()
    config["strengths_resolved"] = [float(s) for s in strengths]
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    edited_manifest_path = output_dir / "edited_manifest.csv"
    score_csv_path = output_dir / "gmm_scores_per_file.csv"
    baseline_csv_path = output_dir / "gmm_scores_audiocaps_baseline.csv"
    strength_csv_path = output_dir / "gmm_scores_by_strength.csv"

    if edited_manifest_path.exists() and not args.overwrite_audio:
        print(f"Loading existing edited manifest: {edited_manifest_path}")
        edited_manifest = pd.read_csv(edited_manifest_path)
    else:
        editor, trainer = build_editor_and_trainer(args)
        edited_manifest = generate_or_reuse_edits(args, editor, trainer, source_files, strengths, edited_dir)
        edited_manifest.to_csv(edited_manifest_path, index=False)

        # Free some GPU memory before loading CLAP.
        del trainer
        del editor
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    clap_device = args.clap_device or args.device
    scorer = ClapGMMScorer(
        clap_model_path=args.clap_model_path,
        pca_path=args.pca_path,
        gmm_path=args.gmm_path,
        device=clap_device,
        local_files_only=args.clap_local_files_only,
    )

    if baseline_csv_path.exists() and not args.overwrite_scores:
        print(f"Loading existing baseline scores: {baseline_csv_path}")
        baseline_df = pd.read_csv(baseline_csv_path)
    else:
        baseline_df = scorer.score_files(baseline_files, batch_size=args.clap_batch_size)
        baseline_df["set"] = "audiocaps_test"
        baseline_df.to_csv(baseline_csv_path, index=False)

    edited_paths = [Path(p) for p in edited_manifest["edited_path"].tolist()]
    if score_csv_path.exists() and not args.overwrite_scores:
        print(f"Loading existing edited scores: {score_csv_path}")
        scores_df = pd.read_csv(score_csv_path)
    else:
        scores = scorer.score_files(edited_paths, batch_size=args.clap_batch_size)
        scores = scores.rename(columns={"path": "edited_path", "filename": "edited_filename"})
        scores_df = edited_manifest.merge(scores, on="edited_path", how="left")
        scores_df.to_csv(score_csv_path, index=False)

    grouped = scores_df.groupby("strength", as_index=False).agg(
        n=("log_likelihood", "count"),
        mean_log_likelihood=("log_likelihood", "mean"),
        std_log_likelihood=("log_likelihood", "std"),
        mean_avg_log_likelihood=("avg_log_likelihood", "mean"),
        std_avg_log_likelihood=("avg_log_likelihood", "std"),
    )
    grouped["sem_log_likelihood"] = grouped["std_log_likelihood"] / np.sqrt(grouped["n"].clip(lower=1))
    grouped["sem_avg_log_likelihood"] = grouped["std_avg_log_likelihood"] / np.sqrt(grouped["n"].clip(lower=1))
    grouped = grouped.sort_values("strength")
    grouped.to_csv(strength_csv_path, index=False)

    baseline_mean = float(baseline_df["log_likelihood"].mean())
    baseline_std = float(baseline_df["log_likelihood"].std())
    baseline_avg_mean = float(baseline_df["avg_log_likelihood"].mean())
    baseline_avg_std = float(baseline_df["avg_log_likelihood"].std())

    summary = {
        "n_source_files": int(len(source_files)),
        "n_strengths": int(len(strengths)),
        "n_edited_scores": int(len(scores_df)),
        "n_baseline_files": int(len(baseline_df)),
        "baseline_mean_log_likelihood": baseline_mean,
        "baseline_std_log_likelihood": baseline_std,
        "baseline_mean_avg_log_likelihood": baseline_avg_mean,
        "baseline_std_avg_log_likelihood": baseline_avg_std,
        "pca_dim": scorer.pca_dim,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_curve(grouped, baseline_mean, baseline_std, output_dir)

    print("\nSaved:")
    print(" ", edited_manifest_path)
    print(" ", score_csv_path)
    print(" ", baseline_csv_path)
    print(" ", strength_csv_path)
    print(" ", output_dir / "gmm_likelihood_vs_slider_strength.png")
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
