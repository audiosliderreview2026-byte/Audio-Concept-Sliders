#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from statsmodels.nonparametric.smoothers_lowess import lowess
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor


# ============================================================
# Arguments
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Score existing edited WAVs under CLAP+PCA+GMM and "
            "plot GMM log-likelihood as a function of slider alpha."
        )
    )

    p.add_argument(
        "--edited_wavs_dir",
        required=True,
    )

    p.add_argument(
        "--baseline_audioset_dir",
        required=True,
    )

    p.add_argument(
        "--baseline_plugin_dir",
        required=True,
    )

    p.add_argument(
        "--baseline_synthetic_dir",
        required=True,
    )

    p.add_argument(
        "--pca_path",
        required=True,
    )

    p.add_argument(
        "--gmm_path",
        required=True,
    )

    p.add_argument(
        "--clap_model_path",
        required=True,
    )

    p.add_argument(
        "--clap_local_files_only",
        action="store_true",
    )

    p.add_argument(
        "--output_dir",
        required=True,
    )

    p.add_argument(
        "--extensions",
        nargs="+",
        default=[".wav", ".flac", ".mp3"],
    )

    p.add_argument(
        "--max_edited_files",
        type=int,
        default=None,
    )

    p.add_argument(
        "--max_baseline_files_per_set",
        type=int,
        default=None,
    )

    p.add_argument(
        "--clap_batch_size",
        type=int,
        default=16,
    )

    p.add_argument(
        "--device",
        default=(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    p.add_argument(
        "--strength_token",
        default="__alpha_",
    )

    p.add_argument(
        "--overwrite_scores",
        action="store_true",
    )

    p.add_argument(
        "--target_duration_s",
        type=float,
        default=10.0,
    )


    # --------------------------------------------------------
    # Plot / LOWESS options
    # --------------------------------------------------------

    p.add_argument(
        "--alpha_min",
        type=float,
        default=-12.0,
        help="Minimum alpha shown and used for the regression plot.",
    )

    p.add_argument(
        "--alpha_max",
        type=float,
        default=12.0,
        help="Maximum alpha shown and used for the regression plot.",
    )

    p.add_argument(
        "--lowess_frac",
        type=float,
        default=0.30,
        help=(
            "LOWESS smoothing fraction. Larger values produce "
            "smoother curves."
        ),
    )

    p.add_argument(
        "--bootstrap_samples",
        type=int,
        default=500,
        help=(
            "Number of cluster-bootstrap samples used for the "
            "95%% confidence band."
        ),
    )

    p.add_argument(
        "--bootstrap_seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--regression_grid_size",
        type=int,
        default=250,
    )

    return p.parse_args()


# ============================================================
# Audio file discovery
# ============================================================

def list_audio_files(
    audio_dir: Path,
    extensions: List[str],
    max_files=None,
) -> List[Path]:

    exts = {
        e.lower()
        for e in extensions
    }

    files = sorted(
        [
            p
            for p in audio_dir.rglob("*")
            if p.suffix.lower() in exts
        ]
    )

    if max_files is not None:
        files = files[:max_files]

    return files


# ============================================================
# New edit filename parsing
# ============================================================

def parse_strength_from_filename(
    path: Path,
    strength_token: str = "__alpha_",
) -> float:
    """
    Parse filenames such as:

        sound__edit_07__alpha_m4p213700.wav
        sound__edit_12__alpha_p2p814532.wav

    Returns:

        -4.213700
        +2.814532
    """

    stem = path.stem

    if strength_token not in stem:
        raise ValueError(
            f"Could not find strength token "
            f"{strength_token!r} in filename: "
            f"{path.name}"
        )

    s = stem.split(
        strength_token,
        1,
    )[-1]

    # Protect against possible suffixes such as
    # __reverse_... in roundtrip filenames.
    s = s.split("__")[0]

    if s.startswith("m"):
        sign = -1.0

    elif s.startswith("p"):
        sign = +1.0

    else:
        raise ValueError(
            f"Unknown alpha sign encoding in: "
            f"{path.name}"
        )

    value = float(
        s[1:].replace("p", ".")
    )

    return sign * value


def parse_edit_metadata(
    path: Path,
    strength_token: str = "__alpha_",
) -> dict:
    """
    Extract:

        original_sound
        edit_index
        strength

    from filenames such as:

        original__edit_07__alpha_m4p213700.wav
    """

    stem = path.stem

    marker = "__edit_"

    if marker not in stem:
        raise ValueError(
            f"Could not find '__edit_' in "
            f"filename: {path.name}"
        )

    original_sound = stem.split(
        marker,
        1,
    )[0]

    match = re.search(
        r"__edit_(\d+)",
        stem,
    )

    if match is None:
        raise ValueError(
            f"Could not parse edit index from: "
            f"{path.name}"
        )

    edit_index = int(
        match.group(1)
    )

    strength = parse_strength_from_filename(
        path,
        strength_token,
    )

    return {
        "original_sound": original_sound,
        "edit_index": edit_index,
        "strength": strength,
    }


# ============================================================
# CLAP + PCA + GMM scorer
# ============================================================

class ClapGMMScorer:
    def __init__(
        self,
        clap_model_path: str,
        pca_path: str,
        gmm_path: str,
        device: str,
        local_files_only: bool,
        target_duration_s: float | None = 10.0,
    ):
        self.device = device

        self.processor = (
            ClapProcessor.from_pretrained(
                clap_model_path,
                local_files_only=local_files_only,
            )
        )

        self.model = (
            ClapModel.from_pretrained(
                clap_model_path,
                local_files_only=local_files_only,
            )
            .to(device)
        )

        self.model.eval()

        with open(
            pca_path,
            "rb",
        ) as f:
            self.pca = pickle.load(f)

        with open(
            gmm_path,
            "rb",
        ) as f:
            self.gmm = pickle.load(f)

        self.target_sr = int(
            self.processor
            .feature_extractor
            .sampling_rate
        )

        self.pca_dim = int(
            getattr(
                self.pca,
                "n_components_",
                getattr(
                    self.pca,
                    "n_components",
                    -1,
                ),
            )
        )

        self.target_duration_s = (
            target_duration_s
        )


    def _load_for_clap(
        self,
        path: Path,
    ) -> np.ndarray:

        wav, sr = sf.read(
            str(path),
            always_2d=False,
        )

        if getattr(
            wav,
            "ndim",
            1,
        ) == 2:
            wav = wav.mean(
                axis=1
            )

        wav = wav.astype(
            np.float32
        )

        if wav.size == 0:
            raise ValueError(
                f"Empty audio: {path}"
            )

        peak = float(
            np.max(
                np.abs(wav)
            )
        )

        if peak > 1.0:
            wav = wav / peak

        if sr != self.target_sr:
            wav = librosa.resample(
                wav,
                orig_sr=sr,
                target_sr=self.target_sr,
            )

        if self.target_duration_s is not None:

            n = int(
                round(
                    self.target_duration_s
                    * self.target_sr
                )
            )

            if len(wav) < n:

                wav = np.pad(
                    wav,
                    (
                        0,
                        n - len(wav),
                    ),
                )

            else:

                wav = wav[:n]

        return wav.astype(
            np.float32
        )


    @torch.no_grad()
    def embed_files(
        self,
        paths: List[Path],
        batch_size: int = 16,
    ) -> Tuple[np.ndarray, List[Path]]:

        all_embs = []
        kept = []

        for start in tqdm(
            range(
                0,
                len(paths),
                batch_size,
            ),
            desc="CLAP embedding batches",
        ):

            batch_paths = paths[
                start:start + batch_size
            ]

            audios = []
            valid_paths = []

            for path in batch_paths:

                try:

                    audios.append(
                        self._load_for_clap(
                            path
                        )
                    )

                    valid_paths.append(
                        path
                    )

                except Exception as e:

                    print(
                        f"[WARN] skipping "
                        f"{path}: {e}"
                    )

            if not audios:
                continue

            inputs = self.processor(
                audios=audios,
                sampling_rate=self.target_sr,
                return_tensors="pt",
                padding=True,
            )

            inputs = {
                k: v.to(self.device)
                for k, v in inputs.items()
            }

            emb = (
                self.model
                .get_audio_features(
                    **inputs
                )
            )

            emb = (
                torch.nn.functional
                .normalize(
                    emb,
                    dim=-1,
                )
            )

            all_embs.append(
                emb.cpu().numpy()
            )

            kept.extend(
                valid_paths
            )

        if not all_embs:

            return (
                np.empty(
                    (0, 0),
                    dtype=np.float32,
                ),
                [],
            )

        return (
            np.concatenate(
                all_embs,
                axis=0,
            ),
            kept,
        )


    def score_files(
        self,
        paths: List[Path],
        batch_size: int = 16,
        set_name: str = "",
    ) -> pd.DataFrame:

        emb, kept = self.embed_files(
            paths,
            batch_size=batch_size,
        )

        if len(kept) == 0:

            return pd.DataFrame(
                columns=[
                    "set",
                    "path",
                    "filename",
                    "log_likelihood",
                    "avg_log_likelihood",
                ]
            )

        z = self.pca.transform(
            emb
        )

        ll = self.gmm.score_samples(
            z
        )

        return pd.DataFrame(
            {
                "set": set_name,

                "path": [
                    str(p)
                    for p in kept
                ],

                "filename": [
                    p.name
                    for p in kept
                ],

                "log_likelihood": ll,

                "avg_log_likelihood": (
                    ll / z.shape[1]
                ),
            }
        )


# ============================================================
# LOWESS utilities
# ============================================================

def fit_lowess_on_grid(
    x: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    frac: float,
) -> np.ndarray:
    """
    Fit LOWESS to (x, y) and interpolate the fitted curve
    onto a common x grid.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.full(
            grid.shape,
            np.nan,
            dtype=float,
        )

    order = np.argsort(
        x
    )

    x = x[order]
    y = y[order]

    fitted = lowess(
        endog=y,
        exog=x,
        frac=frac,
        it=1,
        return_sorted=True,
    )

    fit_x = fitted[:, 0]
    fit_y = fitted[:, 1]


    # np.interp requires unique-ish increasing x.
    # LOWESS may contain duplicate x values if the input
    # contains duplicate slider strengths.
    fit_df = pd.DataFrame(
        {
            "x": fit_x,
            "y": fit_y,
        }
    )

    fit_df = (
        fit_df
        .groupby(
            "x",
            as_index=False,
        )["y"]
        .mean()
        .sort_values("x")
    )

    if len(fit_df) < 2:
        return np.full(
            grid.shape,
            np.nan,
            dtype=float,
        )

    result = np.interp(
        grid,
        fit_df["x"].to_numpy(),
        fit_df["y"].to_numpy(),
        left=np.nan,
        right=np.nan,
    )

    return result


def cluster_bootstrap_lowess(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    cluster_col: str,
    grid: np.ndarray,
    frac: float,
    n_bootstrap: int,
    seed: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Fit a LOWESS curve to all observations and estimate a
    95% confidence band using a cluster bootstrap.

    Entire original sounds are resampled, rather than treating
    the individual edits as independent observations.
    """

    central = fit_lowess_on_grid(
        df[x_col].to_numpy(),
        df[y_col].to_numpy(),
        grid,
        frac,
    )

    clusters = (
        df[cluster_col]
        .dropna()
        .unique()
    )

    if len(clusters) < 2:

        print(
            "[WARN] Fewer than two original sounds. "
            "Cannot compute cluster-bootstrap CI."
        )

        nan_array = np.full(
            grid.shape,
            np.nan,
        )

        return (
            central,
            nan_array,
            nan_array,
        )

    rng = np.random.default_rng(
        seed
    )

    bootstrap_curves = []

    grouped = {
        cluster: (
            df[
                df[cluster_col]
                == cluster
            ]
            .copy()
        )
        for cluster in clusters
    }


    print(
        f"Bootstrap: {n_bootstrap} samples "
        f"over {len(clusters)} original sounds..."
    )


    for _ in tqdm(
        range(n_bootstrap),
        desc="Cluster bootstrap",
    ):

        sampled_clusters = rng.choice(
            clusters,
            size=len(clusters),
            replace=True,
        )

        pieces = []

        for bootstrap_id, cluster in enumerate(
            sampled_clusters
        ):

            piece = grouped[
                cluster
            ].copy()

            # Give repeated bootstrap draws of the same
            # original distinct temporary identities.
            piece["_bootstrap_cluster"] = (
                bootstrap_id
            )

            pieces.append(
                piece
            )

        boot_df = pd.concat(
            pieces,
            ignore_index=True,
        )

        curve = fit_lowess_on_grid(
            boot_df[x_col].to_numpy(),
            boot_df[y_col].to_numpy(),
            grid,
            frac,
        )

        bootstrap_curves.append(
            curve
        )


    bootstrap_curves = np.asarray(
        bootstrap_curves
    )


    with np.errstate(
        all="ignore"
    ):

        lower = np.nanpercentile(
            bootstrap_curves,
            2.5,
            axis=0,
        )

        upper = np.nanpercentile(
            bootstrap_curves,
            97.5,
            axis=0,
        )


    return (
        central,
        lower,
        upper,
    )


# ============================================================
# Plot
# ============================================================

def plot_regression(
    edited_df: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    output_dir: Path,
    alpha_min: float,
    alpha_max: float,
    lowess_frac: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
    regression_grid_size: int,
):
    """
    Plot:
      - all edited observations as faint scatter points
      - LOWESS curve across slider strength
      - 95% cluster-bootstrap confidence band
      - median baseline likelihoods as horizontal lines
    """

    plot_df = (
        edited_df[
            edited_df["strength"].between(
                alpha_min,
                alpha_max,
            )
        ]
        .copy()
        .sort_values("strength")
    )


    if len(plot_df) == 0:
        raise RuntimeError(
            "No edited observations fall inside "
            f"[{alpha_min}, {alpha_max}]."
        )


    print(
        f"\nPlotting {len(plot_df)} edited observations "
        f"from {plot_df['original_sound'].nunique()} "
        f"original sounds."
    )


    grid = np.linspace(
        alpha_min,
        alpha_max,
        regression_grid_size,
    )


    (
        smooth,
        ci_lower,
        ci_upper,
    ) = cluster_bootstrap_lowess(
        df=plot_df,
        x_col="strength",
        y_col="log_likelihood",
        cluster_col="original_sound",
        grid=grid,
        frac=lowess_frac,
        n_bootstrap=bootstrap_samples,
        seed=bootstrap_seed,
    )


    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )


    # Raw edited observations
    plt.scatter(
        plot_df["strength"],
        plot_df["log_likelihood"],
        s=18,
        alpha=0.16,
        label="Individual edited sounds",
    )


    # 95% cluster-bootstrap confidence interval
    valid_ci = (
        np.isfinite(ci_lower)
        & np.isfinite(ci_upper)
    )

    if np.any(valid_ci):

        plt.fill_between(
            grid[valid_ci],
            ci_lower[valid_ci],
            ci_upper[valid_ci],
            alpha=0.20,
            label="95% bootstrap CI",
        )


    # LOWESS central curve
    valid_smooth = np.isfinite(
        smooth
    )

    plt.plot(
        grid[valid_smooth],
        smooth[valid_smooth],
        linewidth=3.0,
        label="LOWESS",
    )


    # --------------------------------------------------------
    # Baselines
    # --------------------------------------------------------

    baseline_styles = {
        "audioset": "--",
        "plugin": "-.",
        "synthetic": ":",
    }

    baseline_labels = {
        "audioset": "AudioSet",
        "plugin": "Plugin",
        "synthetic": "Synthetic",
    }


    for set_name in [
        "audioset",
        "plugin",
        "synthetic",
    ]:

        sub = baseline_summary[
            baseline_summary["set"]
            == set_name
        ]

        if len(sub) == 0:

            print(
                f"[WARN] No baseline summary "
                f"for {set_name}; skipping line."
            )

            continue

        value = float(
            sub[
                "median_log_likelihood"
            ].iloc[0]
        )

        plt.axhline(
            value,
            linestyle=baseline_styles[
                set_name
            ],
            linewidth=2.2,
            label=(
                f"{baseline_labels[set_name]} "
                f"baseline ({value:.1f})"
            ),
        )


    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1,
        alpha=0.5,
    )

    plt.xlim(
        alpha_min,
        alpha_max,
    )

    plt.xlabel(
        "Slider strength (α)"
    )

    plt.ylabel(
        "GMM log-likelihood in CLAP-PCA space"
    )

    plt.title(
        "Footstep GMM log-likelihood vs slider strength"
    )

    plt.grid(
        True,
        alpha=0.25,
    )

    plt.legend(
        loc="center left",
        bbox_to_anchor=(
            1.02,
            0.5,
        ),
    )

    plt.tight_layout()


    png_path = (
        output_dir
        / "gmm_loglikelihood_vs_slider_strength.png"
    )

    pdf_path = (
        output_dir
        / "gmm_loglikelihood_vs_slider_strength.pdf"
    )


    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------------
    # Save regression itself
    # --------------------------------------------------------

    regression_df = pd.DataFrame(
        {
            "strength": grid,
            "lowess_log_likelihood": smooth,
            "ci95_lower": ci_lower,
            "ci95_upper": ci_upper,
        }
    )

    regression_path = (
        output_dir
        / "gmm_lowess_regression.csv"
    )

    regression_df.to_csv(
        regression_path,
        index=False,
    )


    return (
        png_path,
        pdf_path,
        regression_path,
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()


    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # Find edited files
    # --------------------------------------------------------

    edited_files = list_audio_files(
        Path(
            args.edited_wavs_dir
        ),
        args.extensions,
        args.max_edited_files,
    )


    # --------------------------------------------------------
    # Find baseline files
    # --------------------------------------------------------

    baseline_sets = {

        "audioset": list_audio_files(
            Path(
                args.baseline_audioset_dir
            ),
            args.extensions,
            args.max_baseline_files_per_set,
        ),

        "plugin": list_audio_files(
            Path(
                args.baseline_plugin_dir
            ),
            args.extensions,
            args.max_baseline_files_per_set,
        ),

        "synthetic": list_audio_files(
            Path(
                args.baseline_synthetic_dir
            ),
            args.extensions,
            args.max_baseline_files_per_set,
        ),
    }


    print(
        f"Edited files: "
        f"{len(edited_files)}"
    )


    for name, files in baseline_sets.items():

        print(
            f"Baseline {name}: "
            f"{len(files)} files"
        )

        if len(files) == 0:

            print(
                f"[WARN] No supported audio files "
                f"found for baseline '{name}'."
            )


    if len(edited_files) == 0:

        raise RuntimeError(
            f"No edited files found in "
            f"{args.edited_wavs_dir}"
        )


    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            vars(args),
            f,
            indent=2,
        )


    # --------------------------------------------------------
    # Output files
    # --------------------------------------------------------

    edited_score_csv = (
        output_dir
        / "gmm_scores_existing_edits.csv"
    )

    baseline_score_csv = (
        output_dir
        / "gmm_scores_baselines.csv"
    )

    baseline_summary_csv = (
        output_dir
        / "gmm_baseline_summary.csv"
    )


    # --------------------------------------------------------
    # Scorer
    # --------------------------------------------------------

    scorer = ClapGMMScorer(
        clap_model_path=args.clap_model_path,
        pca_path=args.pca_path,
        gmm_path=args.gmm_path,
        device=args.device,
        local_files_only=args.clap_local_files_only,
        target_duration_s=args.target_duration_s,
    )


    # --------------------------------------------------------
    # Load cached scores OR recompute
    # --------------------------------------------------------

    if (
        edited_score_csv.exists()
        and baseline_score_csv.exists()
        and not args.overwrite_scores
    ):

        print(
            "\nLoading existing scores."
        )

        print(
            "Use --overwrite_scores to recompute them."
        )

        edited_df = pd.read_csv(
            edited_score_csv
        )

        baseline_df = pd.read_csv(
            baseline_score_csv
        )


        # ----------------------------------------------------
        # Backward compatibility:
        # add metadata if loading an older score CSV.
        # ----------------------------------------------------

        if "edited_path" not in edited_df.columns:

            if "path" in edited_df.columns:

                edited_df = edited_df.rename(
                    columns={
                        "path": "edited_path",
                    }
                )


        if "edited_filename" not in edited_df.columns:

            if "filename" in edited_df.columns:

                edited_df = edited_df.rename(
                    columns={
                        "filename":
                        "edited_filename",
                    }
                )


        if (
            "strength"
            not in edited_df.columns
        ):

            edited_df[
                "strength"
            ] = [

                parse_strength_from_filename(
                    Path(p),
                    args.strength_token,
                )

                for p
                in edited_df[
                    "edited_path"
                ]
            ]


        if (
            "original_sound"
            not in edited_df.columns
            or
            "edit_index"
            not in edited_df.columns
        ):

            metadata = [

                parse_edit_metadata(
                    Path(p),
                    args.strength_token,
                )

                for p
                in edited_df[
                    "edited_path"
                ]
            ]

            edited_df[
                "original_sound"
            ] = [
                m["original_sound"]
                for m in metadata
            ]

            edited_df[
                "edit_index"
            ] = [
                m["edit_index"]
                for m in metadata
            ]


        # Save upgraded CSV
        edited_df.to_csv(
            edited_score_csv,
            index=False,
        )


    else:

        # ====================================================
        # Edited sounds
        # ====================================================

        print(
            "\nScoring edited sounds..."
        )

        edited_df = scorer.score_files(
            edited_files,
            batch_size=args.clap_batch_size,
            set_name="edited",
        )


        edited_df = edited_df.rename(
            columns={
                "path":
                "edited_path",

                "filename":
                "edited_filename",
            }
        )


        # Parse all filename metadata
        metadata = [

            parse_edit_metadata(
                Path(p),
                args.strength_token,
            )

            for p
            in edited_df[
                "edited_path"
            ]
        ]


        edited_df[
            "original_sound"
        ] = [
            m["original_sound"]
            for m in metadata
        ]

        edited_df[
            "edit_index"
        ] = [
            m["edit_index"]
            for m in metadata
        ]

        edited_df[
            "strength"
        ] = [
            m["strength"]
            for m in metadata
        ]


        # Put useful metadata first
        edited_df = edited_df[
            [
                "set",
                "original_sound",
                "edit_index",
                "strength",
                "edited_filename",
                "edited_path",
                "log_likelihood",
                "avg_log_likelihood",
            ]
        ]


        edited_df = (
            edited_df
            .sort_values(
                [
                    "original_sound",
                    "strength",
                ]
            )
            .reset_index(
                drop=True
            )
        )


        edited_df.to_csv(
            edited_score_csv,
            index=False,
        )


        # ====================================================
        # Baselines
        # ====================================================

        print(
            "\nScoring baseline sounds..."
        )

        baseline_dfs = []


        for (
            set_name,
            files,
        ) in baseline_sets.items():

            if len(files) == 0:

                print(
                    f"[WARN] Skipping empty "
                    f"baseline set: {set_name}"
                )

                continue


            print(
                f"\nScoring baseline: "
                f"{set_name}"
            )


            df_set = scorer.score_files(
                files,
                batch_size=args.clap_batch_size,
                set_name=set_name,
            )


            baseline_dfs.append(
                df_set
            )


        if len(
            baseline_dfs
        ) == 0:

            raise RuntimeError(
                "No valid baseline scores computed."
            )


        baseline_df = pd.concat(
            baseline_dfs,
            ignore_index=True,
        )


        baseline_df.to_csv(
            baseline_score_csv,
            index=False,
        )


    # ========================================================
    # Baseline summary
    # ========================================================

    baseline_summary = (
        baseline_df
        .groupby(
            "set",
            as_index=False,
        )
        .agg(
            n=(
                "log_likelihood",
                "count",
            ),

            median_log_likelihood=(
                "log_likelihood",
                "median",
            ),

            mean_log_likelihood=(
                "log_likelihood",
                "mean",
            ),

            q25_log_likelihood=(
                "log_likelihood",
                lambda x:
                x.quantile(0.25),
            ),

            q75_log_likelihood=(
                "log_likelihood",
                lambda x:
                x.quantile(0.75),
            ),

            median_avg_log_likelihood=(
                "avg_log_likelihood",
                "median",
            ),

            mean_avg_log_likelihood=(
                "avg_log_likelihood",
                "mean",
            ),
        )
    )


    baseline_summary.to_csv(
        baseline_summary_csv,
        index=False,
    )


    # ========================================================
    # Dataset diagnostics
    # ========================================================

    n_originals = int(
        edited_df[
            "original_sound"
        ]
        .nunique()
    )

    n_strengths = int(
        edited_df[
            "strength"
        ]
        .nunique()
    )


    edits_per_original = (
        edited_df
        .groupby(
            "original_sound"
        )
        .size()
    )


    print(
        "\nEdited dataset:"
    )

    print(
        f"  Edited sounds: "
        f"{len(edited_df)}"
    )

    print(
        f"  Original sounds: "
        f"{n_originals}"
    )

    print(
        f"  Unique strengths: "
        f"{n_strengths}"
    )

    print(
        f"  Edits/original: "
        f"min={edits_per_original.min()}, "
        f"median={edits_per_original.median():.1f}, "
        f"max={edits_per_original.max()}"
    )

    print(
        f"  Alpha range: "
        f"{edited_df['strength'].min():+.4f} "
        f"to "
        f"{edited_df['strength'].max():+.4f}"
    )


    # ========================================================
    # Plot regression
    # ========================================================

    (
        plot_png,
        plot_pdf,
        regression_csv,
    ) = plot_regression(
        edited_df=edited_df,
        baseline_summary=baseline_summary,
        output_dir=output_dir,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        lowess_frac=args.lowess_frac,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        regression_grid_size=args.regression_grid_size,
    )


    # ========================================================
    # Summary
    # ========================================================

    summary = {

        "n_edited_files":
            int(
                len(
                    edited_df
                )
            ),

        "n_original_sounds":
            n_originals,

        "n_unique_strengths":
            n_strengths,

        "n_baseline_files":
            int(
                len(
                    baseline_df
                )
            ),

        "baseline_sets_present":
            sorted(
                baseline_df[
                    "set"
                ]
                .unique()
                .tolist()
            ),

        "pca_dim":
            scorer.pca_dim,

        "metric":
            (
                "GMM log-likelihood "
                "in CLAP-PCA space"
            ),

        "regression":
            "LOWESS",

        "lowess_frac":
            args.lowess_frac,

        "confidence_interval":
            (
                "95% cluster bootstrap "
                "over original sounds"
            ),

        "bootstrap_samples":
            args.bootstrap_samples,

        "plot_alpha_min":
            args.alpha_min,

        "plot_alpha_max":
            args.alpha_max,
    }


    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )


    # ========================================================
    # Done
    # ========================================================

    print(
        "\nSaved:"
    )

    print(
        " ",
        edited_score_csv,
    )

    print(
        " ",
        baseline_score_csv,
    )

    print(
        " ",
        baseline_summary_csv,
    )

    print(
        " ",
        regression_csv,
    )

    print(
        " ",
        plot_png,
    )

    print(
        " ",
        plot_pdf,
    )


    print(
        "\nSummary:"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()