#!/usr/bin/env python3
"""
CLAP-based emotion alignment evaluation for footstep sets.

Computes CLAP similarities to angry/calm text prompt ensembles and an interpretable axis:
    emotion_axis = mean_sim(angry_prompts) - mean_sim(calm_prompts)

Outputs:
  - scores.csv
  - set_summary.csv
  - embeddings.npz
  - figures/*.png

Example:
python clap_emotion_alignment_eval.py \
  --set angry1=/path/to/angry_footsteps \
  --set angry2=/path/to/edited/angry2 \
  --set neutral=/path/to/neutral_footsteps \
  --set calm1=/path/to/calm_footsteps \
  --set calm2=/path/to/edited/calm2 \
  --output_dir /path/to/clap_emotion_eval \
  --device cuda \
  --batch_size 32 \
  --max_plot_points_per_set 120
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SCRIPT_VERSION = "2026-05-28-clap-emotion-eval-v2"
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}

DEFAULT_ANGRY_PROMPTS = [
    "angry",
    "aggressive",
    "furious",
    "tense",
    "hostile",
    "violent",
]

DEFAULT_CALM_PROMPTS = [
    "calm",
    "relaxed",
    "peaceful",
    "soothing",
    "tranquils",
    "gentle",
]

DEFAULT_SET_ORDER = ["calm1", "calm2", "neutral", "angry1", "angry2"]


@dataclass
class AudioItem:
    set_name: str
    path: Path


def parse_set_arg(s: str) -> Tuple[str, Path]:
    if "=" not in s:
        raise argparse.ArgumentTypeError("--set must have format name=/path/to/folder")
    name, path = s.split("=", 1)
    name = name.strip()
    path = Path(path).expanduser()
    if not name:
        raise argparse.ArgumentTypeError("Set name cannot be empty.")
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Set folder does not exist: {path}")
    return name, path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--set", dest="sets", type=parse_set_arg, action="append", required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--limit_per_set", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--backend", choices=["laion_clap", "transformers"], default="laion_clap")
    p.add_argument("--clap_checkpoint", type=str, default=None)
    p.add_argument("--laion_model_id", type=int, default=1)

    p.add_argument("--angry_prompts", type=str, nargs="*", default=DEFAULT_ANGRY_PROMPTS)
    p.add_argument("--calm_prompts", type=str, nargs="*", default=DEFAULT_CALM_PROMPTS)

    p.add_argument("--max_plot_points_per_set", type=int, default=120)
    p.add_argument("--kmeans_k", type=int, default=3)
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--no_cache", action="store_true")

    p.add_argument("--clap_model_path", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")


    return p.parse_args()


def list_audio_files(folder: Path, recursive: bool) -> List[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted([p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in AUDIO_EXTS])


def collect_items(sets, recursive: bool, limit_per_set: int, seed: int) -> List[AudioItem]:
    rng = random.Random(seed)
    items = []
    for name, folder in sets:
        files = list_audio_files(folder, recursive)
        if limit_per_set and len(files) > limit_per_set:
            files = sorted(rng.sample(files, limit_per_set))
        print(f"[INFO] {name}: {len(files)} files from {folder}", flush=True)
        items.extend(AudioItem(name, p) for p in files)
    if not items:
        raise RuntimeError("No audio files found.")
    return items


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class LaionClapBackend:
    def __init__(self, device: torch.device, checkpoint: Optional[str], model_id: int):
        import laion_clap

        self.device = device
        self.model = laion_clap.CLAP_Module(enable_fusion=False, device=str(device))

        if checkpoint:
            print(f"[INFO] Loading LAION-CLAP checkpoint: {checkpoint}", flush=True)
            try:
                self.model.load_ckpt(ckpt=checkpoint)
            except TypeError:
                self.model.load_ckpt(checkpoint_path=checkpoint)
        else:
            print(f"[INFO] Loading LAION-CLAP model_id={model_id}", flush=True)
            self.model.load_ckpt(model_id=model_id)

        if hasattr(self.model, "eval"):
            self.model.eval()

    @torch.no_grad()
    def encode_audio_files(self, paths: List[Path], batch_size: int) -> np.ndarray:
        all_embs = []
        str_paths = [str(p) for p in paths]
        n_batches = math.ceil(len(str_paths) / batch_size)

        for start in range(0, len(str_paths), batch_size):
            batch = str_paths[start : start + batch_size]
            print(f"[CLAP] audio batch {start // batch_size + 1}/{n_batches}", flush=True)
            emb = self.model.get_audio_embedding_from_filelist(x=batch, use_tensor=True)
            if not torch.is_tensor(emb):
                emb = torch.tensor(emb)
            emb = l2_normalize(emb.float().to(self.device)).cpu().numpy()
            all_embs.append(emb)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return np.concatenate(all_embs, axis=0)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        emb = self.model.get_text_embedding(texts, use_tensor=True)
        if not torch.is_tensor(emb):
            emb = torch.tensor(emb)
        emb = l2_normalize(emb.float().to(self.device)).cpu().numpy()
        return emb


class TransformersClapBackend:
    def __init__(self, device: torch.device, model_path: str, local_files_only: bool = True):
        from transformers import ClapModel, ClapProcessor
    
        self.device = device
        self.processor = ClapProcessor.from_pretrained(
            model_path,
            local_files_only=local_files_only,
        )
        self.model = ClapModel.from_pretrained(
            model_path,
            local_files_only=local_files_only,
        ).to(device)
        self.model.eval()

    def _load_audio(self, path: Path, target_sr: int = 48000) -> np.ndarray:
        import librosa

        y, sr = sf.read(str(path), always_2d=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        peak = np.max(np.abs(y)) if y.size else 0.0
        if peak > 1:
            y = y / peak
        return y

    @torch.no_grad()
    def encode_audio_files(self, paths: List[Path], batch_size: int) -> np.ndarray:
        all_embs = []
        n_batches = math.ceil(len(paths) / batch_size)

        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            print(f"[CLAP] audio batch {start // batch_size + 1}/{n_batches}", flush=True)
            audios = [self._load_audio(p) for p in batch_paths]
            inputs = self.processor(audios=audios, sampling_rate=48000, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            emb = self.model.get_audio_features(**inputs)
            emb = l2_normalize(emb.float()).cpu().numpy()
            all_embs.append(emb)

        return np.concatenate(all_embs, axis=0)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model.get_text_features(**inputs)
        emb = l2_normalize(emb.float()).cpu().numpy()
        return emb


def make_backend(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    if args.backend == "laion_clap":
        return LaionClapBackend(device, args.clap_checkpoint, args.laion_model_id)

    if args.clap_model_path is None:
        raise ValueError("--clap_model_path is required with --backend transformers")

    return TransformersClapBackend(
        device=device,
        model_path=args.clap_model_path,
        local_files_only=args.local_files_only or True,
    )


def compute_or_load_embeddings(args, backend, items):
    cache_path = args.output_dir / "embeddings.npz"
    paths = [str(it.path) for it in items]
    set_names = [it.set_name for it in items]
    prompts = args.angry_prompts + args.calm_prompts

    meta = {
        "script_version": SCRIPT_VERSION,
        "backend": args.backend,
        "paths": paths,
        "set_names": set_names,
        "angry_prompts": args.angry_prompts,
        "calm_prompts": args.calm_prompts,
    }

    if cache_path.exists() and not args.no_cache:
        print(f"[INFO] Loading cached embeddings: {cache_path}", flush=True)
        data = np.load(cache_path, allow_pickle=True)
        cached_meta = json.loads(str(data["meta"].item()))
        if (
            cached_meta.get("paths") == paths
            and cached_meta.get("angry_prompts") == args.angry_prompts
            and cached_meta.get("calm_prompts") == args.calm_prompts
        ):
            return data["audio_emb"], data["text_emb"], cached_meta
        print("[WARN] Cache metadata mismatch; recomputing.", flush=True)

    audio_emb = backend.encode_audio_files([it.path for it in items], args.batch_size)
    text_emb = backend.encode_texts(prompts)

    np.savez_compressed(cache_path, audio_emb=audio_emb, text_emb=text_emb, meta=json.dumps(meta))
    print(f"[INFO] Saved embeddings: {cache_path}", flush=True)
    return audio_emb, text_emb, meta


def make_scores_dataframe(items, audio_emb, text_emb, args):
    sims = audio_emb @ text_emb.T
    n_angry = len(args.angry_prompts)

    angry_sims = sims[:, :n_angry]
    calm_sims = sims[:, n_angry:]

    df = pd.DataFrame({
        "set": [it.set_name for it in items],
        "path": [str(it.path) for it in items],
        "filename": [it.path.name for it in items],
        "stem": [it.path.stem for it in items],
        "sim_angry_mean": angry_sims.mean(axis=1),
        "sim_calm_mean": calm_sims.mean(axis=1),
    })
    df["emotion_axis_angry_minus_calm"] = df["sim_angry_mean"] - df["sim_calm_mean"]
    df["confidence_abs_axis"] = df["emotion_axis_angry_minus_calm"].abs()
    df["predicted_side"] = np.where(df["sim_angry_mean"] > df["sim_calm_mean"], "angry", "calm")

    for j, prompt in enumerate(args.angry_prompts):
        df[f"sim_angry_prompt_{j:02d}"] = angry_sims[:, j]
    for j, prompt in enumerate(args.calm_prompts):
        df[f"sim_calm_prompt_{j:02d}"] = calm_sims[:, j]

    return df


def ordered_sets(df):
    present = list(df["set"].unique())
    ordered = [s for s in DEFAULT_SET_ORDER if s in present]
    ordered += [s for s in present if s not in ordered]
    return ordered


def save_summary(df, output_dir):
    rows = []
    for set_name, g in df.groupby("set"):
        rows.append({
            "set": set_name,
            "n": len(g),
            "sim_angry_mean": g["sim_angry_mean"].mean(),
            "sim_angry_std": g["sim_angry_mean"].std(),
            "sim_calm_mean": g["sim_calm_mean"].mean(),
            "sim_calm_std": g["sim_calm_mean"].std(),
            "emotion_axis_mean": g["emotion_axis_angry_minus_calm"].mean(),
            "emotion_axis_std": g["emotion_axis_angry_minus_calm"].std(),
            "fraction_predicted_angry": (g["predicted_side"] == "angry").mean(),
            "fraction_predicted_calm": (g["predicted_side"] == "calm").mean(),
        })

    summary = pd.DataFrame(rows)
    order = ordered_sets(df)
    summary["set"] = pd.Categorical(summary["set"], categories=order, ordered=True)
    summary = summary.sort_values("set")
    summary.to_csv(output_dir / "set_summary.csv", index=False)
    return summary


def sample_for_plot(df, max_per_set, seed):
    if max_per_set <= 0:
        return df.copy()
    return (
        df.groupby("set", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), max_per_set), random_state=seed))
        .reset_index(drop=True)
    )


def fig_axis_distribution(df, fig_dir, max_points, dpi, seed):
    rng = np.random.default_rng(seed)
    order = ordered_sets(df)
    plot_df = sample_for_plot(df, max_points, seed)

    fig, ax = plt.subplots(figsize=(10, 5))
    data = [df.loc[df["set"] == s, "emotion_axis_angry_minus_calm"].values for s in order]
    parts = ax.violinplot(data, positions=np.arange(len(order)), showmeans=True, showextrema=True)

    for body in parts["bodies"]:
        body.set_alpha(0.35)

    for i, s in enumerate(order):
        y = plot_df.loc[plot_df["set"] == s, "emotion_axis_angry_minus_calm"].values
        x = np.full_like(y, i, dtype=float) + rng.normal(0, 0.055, size=len(y))
        ax.scatter(x, y, s=10, alpha=0.45)

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel("CLAP emotion axis: sim(angry prompts) - sim(calm prompts)")
    ax.set_title("Distribution of angry-minus-calm CLAP alignment")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_emotion_axis_distribution.png", dpi=dpi)
    plt.close(fig)


def fig_similarity_scatter(df, fig_dir, max_points, dpi, seed):
    order = ordered_sets(df)
    plot_df = sample_for_plot(df, max_points, seed)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for s in order:
        g = plot_df[plot_df["set"] == s]
        ax.scatter(g["sim_calm_mean"], g["sim_angry_mean"], s=16, alpha=0.55, label=s)

    min_v = min(plot_df["sim_calm_mean"].min(), plot_df["sim_angry_mean"].min())
    max_v = max(plot_df["sim_calm_mean"].max(), plot_df["sim_angry_mean"].max())
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", linewidth=1)

    ax.set_xlabel("CLAP similarity to calm prompt set")
    ax.set_ylabel("CLAP similarity to angry prompt set")
    ax.set_title("Prompt-space alignment plane")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_angry_vs_calm_similarity_scatter.png", dpi=dpi)
    plt.close(fig)


def fig_mean_bars_with_ci(df, fig_dir, dpi):
    order = ordered_sets(df)
    means, cis = [], []

    for s in order:
        y = df.loc[df["set"] == s, "emotion_axis_angry_minus_calm"].values
        means.append(y.mean())
        cis.append(1.96 * y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(np.arange(len(order)), means, yerr=cis, capsize=4)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel("Mean emotion axis ± 95% CI")
    ax.set_title("Average CLAP emotion alignment by set")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_mean_emotion_axis_ci.png", dpi=dpi)
    plt.close(fig)


def normalize_stem_for_pairing(stem):
    suffixes = [
        "_edited_angry2",
        "_edited_calm2",
        "_angry2",
        "_calm2",
        "_angry1",
        "_calm1",
        "_edited",
    ]
    out = stem
    changed = True
    while changed:
        changed = False
        for suf in suffixes:
            if out.endswith(suf):
                out = out[: -len(suf)]
                changed = True
    return out


def fig_paired_shifts(df, fig_dir, dpi, seed, max_pairs=80):
    pairs_to_try = [("angry1", "angry2"), ("calm1", "calm2"), ("neutral", "angry2"), ("neutral", "calm2")]
    available = set(df["set"])

    for a, b in pairs_to_try:
        if a not in available or b not in available:
            continue

        ga = df[df["set"] == a].copy()
        gb = df[df["set"] == b].copy()
        ga["pair_key"] = ga["stem"].map(normalize_stem_for_pairing)
        gb["pair_key"] = gb["stem"].map(normalize_stem_for_pairing)

        merged = ga.merge(gb, on="pair_key", suffixes=("_a", "_b"))
        if len(merged) < 3:
            continue

        if len(merged) > max_pairs:
            merged = merged.sample(max_pairs, random_state=seed)

        fig, ax = plt.subplots(figsize=(7, 6))
        for _, r in merged.iterrows():
            x0, y0 = r["sim_calm_mean_a"], r["sim_angry_mean_a"]
            x1, y1 = r["sim_calm_mean_b"], r["sim_angry_mean_b"]
            ax.arrow(
                x0, y0, x1 - x0, y1 - y0,
                length_includes_head=True,
                head_width=0.0015,
                alpha=0.35,
                linewidth=0.8,
            )

        ax.scatter(merged["sim_calm_mean_a"], merged["sim_angry_mean_a"], s=18, alpha=0.65, label=a)
        ax.scatter(merged["sim_calm_mean_b"], merged["sim_angry_mean_b"], s=18, alpha=0.65, label=b)

        min_v = min(
            merged["sim_calm_mean_a"].min(),
            merged["sim_angry_mean_a"].min(),
            merged["sim_calm_mean_b"].min(),
            merged["sim_angry_mean_b"].min(),
        )
        max_v = max(
            merged["sim_calm_mean_a"].max(),
            merged["sim_angry_mean_a"].max(),
            merged["sim_calm_mean_b"].max(),
            merged["sim_angry_mean_b"].max(),
        )
        ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", linewidth=1)

        mean_delta = (
            merged["emotion_axis_angry_minus_calm_b"]
            - merged["emotion_axis_angry_minus_calm_a"]
        ).mean()

        ax.set_xlabel("CLAP similarity to calm prompt set")
        ax.set_ylabel("CLAP similarity to angry prompt set")
        ax.set_title(f"Paired prompt-space shifts: {a} to {b} | mean delta axis={mean_delta:.4f}")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / f"04_paired_shift_{a}_to_{b}.png", dpi=dpi)
        plt.close(fig)


def fig_embedding_pca_clusters(df, audio_emb, fig_dir, max_points, dpi, seed, kmeans_k):
    order = ordered_sets(df)
    plot_df = sample_for_plot(df.assign(row_index=np.arange(len(df))), max_points, seed)
    idx = plot_df["row_index"].values.astype(int)

    X = audio_emb[idx]
    Xz = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(Xz)

    k = min(kmeans_k, len(plot_df))
    if k >= 2:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        cluster = km.fit_predict(Xz)
    else:
        cluster = np.zeros(len(plot_df), dtype=int)

    plot_df = plot_df.copy()
    plot_df["pc1"] = coords[:, 0]
    plot_df["pc2"] = coords[:, 1]
    plot_df["cluster"] = cluster

    fig, ax = plt.subplots(figsize=(8, 6))
    for s in order:
        g = plot_df[plot_df["set"] == s]
        ax.scatter(g["pc1"], g["pc2"], s=18, alpha=0.55, label=s)

    for c in sorted(plot_df["cluster"].unique()):
        g = plot_df[plot_df["cluster"] == c]
        ax.text(g["pc1"].mean(), g["pc2"].mean(), f"C{c}", fontsize=10, ha="center", va="center")

    ax.set_xlabel(f"CLAP audio PCA 1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var.)")
    ax.set_ylabel(f"CLAP audio PCA 2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var.)")
    ax.set_title("CLAP audio embedding space with KMeans cluster labels")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "05_audio_embedding_pca_clusters.png", dpi=dpi)
    plt.close(fig)

    comp = pd.crosstab(plot_df["cluster"], plot_df["set"], normalize="index")
    comp.to_csv(fig_dir.parent / "cluster_composition_on_plotted_subset.csv")

    if k >= 2 and len(set(cluster)) > 1:
        try:
            sil = silhouette_score(Xz, cluster)
            with open(fig_dir.parent / "cluster_silhouette.txt", "w") as f:
                f.write(f"silhouette_on_plotted_subset={sil:.6f}\n")
        except Exception as e:
            with open(fig_dir.parent / "cluster_silhouette.txt", "w") as f:
                f.write(f"Could not compute silhouette: {e}\n")


def fig_set_centroid_map(df, audio_emb, fig_dir, dpi, seed):
    order = ordered_sets(df)
    centroids, labels = [], []

    for s in order:
        idx = df.index[df["set"] == s].to_numpy()
        if len(idx) == 0:
            continue
        c = audio_emb[idx].mean(axis=0)
        c = c / max(np.linalg.norm(c), 1e-12)
        centroids.append(c)
        labels.append(s)

    if len(centroids) < 2:
        return

    X = np.stack(centroids)
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(coords[:, 0], coords[:, 1], marker="o", linewidth=1)
    for label, xy in zip(labels, coords):
        ax.text(xy[0], xy[1], f" {label}", va="center")

    ax.set_xlabel("Centroid PCA 1")
    ax.set_ylabel("Centroid PCA 2")
    ax.set_title("Set centroids in CLAP audio embedding space")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "06_set_centroid_pca_trajectory.png", dpi=dpi)
    plt.close(fig)


def fig_prompt_heatmap(df, fig_dir, dpi):
    order = ordered_sets(df)
    cols = ["sim_calm_mean", "sim_angry_mean", "emotion_axis_angry_minus_calm"]
    mat = []

    for s in order:
        g = df[df["set"] == s]
        mat.append([g[c].mean() for c in cols])

    mat = np.asarray(mat)

    fig, ax = plt.subplots(figsize=(6.8, max(3, 0.45 * len(order) + 1.5)))
    im = ax.imshow(mat, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(["calm sim", "angry sim", "angry-calm axis"], rotation=25, ha="right")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)

    ax.set_title("Mean CLAP prompt alignment by set")
    fig.tight_layout()
    fig.savefig(fig_dir / "07_prompt_alignment_heatmap.png", dpi=dpi)
    plt.close(fig)


def generate_figures(df, audio_emb, args):
    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig_axis_distribution(df, fig_dir, args.max_plot_points_per_set, args.dpi, args.seed)
    fig_similarity_scatter(df, fig_dir, args.max_plot_points_per_set, args.dpi, args.seed)
    fig_mean_bars_with_ci(df, fig_dir, args.dpi)
    fig_paired_shifts(df, fig_dir, args.dpi, args.seed)
    fig_embedding_pca_clusters(df, audio_emb, fig_dir, args.max_plot_points_per_set, args.dpi, args.seed, args.kmeans_k)
    fig_set_centroid_map(df, audio_emb, fig_dir, args.dpi, args.seed)
    fig_prompt_heatmap(df, fig_dir, args.dpi)


def main():
    print(f"[START] {SCRIPT_VERSION}", flush=True)
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    args_for_json = vars(args).copy()
    args_for_json["sets"] = [(n, str(p)) for n, p in args.sets]
    with open(args.output_dir / "args.json", "w") as f:
        json.dump(args_for_json, f, indent=2, default=str)

    items = collect_items(args.sets, args.recursive, args.limit_per_set, args.seed)
    backend = make_backend(args)

    audio_emb, text_emb, meta = compute_or_load_embeddings(args, backend, items)
    df = make_scores_dataframe(items, audio_emb, text_emb, args)

    scores_path = args.output_dir / "scores.csv"
    df.to_csv(scores_path, index=False)
    print(f"[INFO] Saved scores: {scores_path}", flush=True)

    summary = save_summary(df, args.output_dir)
    print("[SUMMARY]", flush=True)
    print(summary.to_string(index=False), flush=True)

    generate_figures(df, audio_emb, args)
    print(f"[DONE] Figures saved in: {args.output_dir / 'figures'}", flush=True)


if __name__ == "__main__":
    main()
