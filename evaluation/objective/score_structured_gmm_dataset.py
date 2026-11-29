#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import ClapFeatureExtractor, ClapModel


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively score a structured LoRA-slider evaluation dataset "
            "with a pretrained CLAP + PCA + GMM model."
        )
    )

    parser.add_argument(
        "--dataset_root",
        required=True,
        help=(
            "Study stimulis root or an edits directory containing levels.json. "
            "Also supports the legacy material/prompt folder layout."
        ),
    )
    parser.add_argument("--originals_root", help="Root containing the reference paths from levels.json.")
    parser.add_argument("--pca_path", required=True)
    parser.add_argument("--gmm_path", required=True)
    parser.add_argument("--clap_model_path", default="laion/clap-htsat-unfused")
    parser.add_argument("--clap_local_files_only", action="store_true")

    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--output_csv_name",
        default="gmm_scores_experiment_format.csv",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".wav", ".flac", ".mp3"],
    )

    parser.add_argument("--clap_batch_size", type=int, default=16)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--overwrite_scores", action="store_true")

    # By default, the positive prompt is assumed to be the angry direction
    # and the negative prompt the calm direction. These can be reversed from
    # the command line if the slider was trained in the opposite direction.
    parser.add_argument(
        "--positive_prompt_label",
        default="prompt_angry",
        help="stimType assigned to positive_prompt_only.wav",
    )
    parser.add_argument(
        "--negative_prompt_label",
        default="prompt_calm",
        help="stimType assigned to negative_prompt_only.wav",
    )

    return parser.parse_args()


# ============================================================
# PATH AND METADATA HELPERS
# ============================================================

def normalized_folder_name(name: str) -> str:
    """Normalize folder names for robust comparisons."""
    return re.sub(r"[\s_-]+", "", name.strip().lower())


def is_audio_file(path: Path, extensions: List[str]) -> bool:
    extensions = {ext.lower() for ext in extensions}
    return path.is_file() and path.suffix.lower() in extensions


def parse_alpha_from_filename(path: Path) -> float:
    """
    Parse alpha values from names such as:

        alpha_002_sp3d22083.wav  ->  +3.22083
        alpha_005_sm3d50088.wav  ->  -3.50088
        alpha_010_s0d0864876.wav ->   0.0864876

    The parser uses the token after the alpha sample index. Supported signs:
      - sp or p: positive
      - sm or m: negative
      - s only: unsigned/positive

    Decimal points encoded with 'd' are restored.
    """
    stem = path.stem
    study_match = re.search(
        r"(?:__edit_\d+__alpha_|_)([pm])(\d+[dp]\d+)$", stem, re.IGNORECASE
    )
    if study_match:
        sign, number = study_match.groups()
        return (-1 if sign.lower() == "m" else 1) * float(re.sub("[dp]", ".", number.lower()))

    match = re.search(
        r"(?:^|_)alpha_\d+_(?P<value>s?[pm]?\d+(?:d\d+)?)"
        r"(?:_|$)",
        stem,
        flags=re.IGNORECASE,
    )

    if match is None:
        raise ValueError(
            "Could not parse alpha from filename "
            f"{path.name!r}. Expected a token such as "
            "'alpha_002_sp3d22083'."
        )

    token = match.group("value").lower()

    if token.startswith("sp"):
        sign = 1.0
        number = token[2:]
    elif token.startswith("sm"):
        sign = -1.0
        number = token[2:]
    elif token.startswith("p"):
        sign = 1.0
        number = token[1:]
    elif token.startswith("m"):
        sign = -1.0
        number = token[1:]
    elif token.startswith("s"):
        sign = 1.0
        number = token[1:]
    else:
        sign = 1.0
        number = token

    number = number.replace("d", ".")
    return sign * float(number)


def make_record(
    path: Path,
    sound_id: str,
    stim_type: str,
    alpha: Optional[float],
    sound_type: str,
) -> dict:
    return {
        "path": str(path),
        "filename": path.name,
        "sound_id": sound_id,
        "stimType": stim_type,
        "alpha": alpha,
        "soundType": sound_type,
    }


def discover_dataset(
    dataset_root: Path,
    extensions: List[str],
    positive_prompt_label: str,
    negative_prompt_label: str,
) -> pd.DataFrame:
    """
    Discover WAV files using the expected hierarchy:

    dataset_root/
      asphalt/
        lora_slider/
        prompt_only/
      concrete/
        lora_slider/
        prompt_only/
      ...
      original for slider/
      training_samples/
        training_prompt_angry/
        training_prompt_calm/

    Output metadata:
      sound_id, stimType, alpha, soundType
    """
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {dataset_root}")

    records = []
    warnings = []

    special_original_names = {
        "originalforslider",
        "originalslider",
        "slideroriginals",
        "originals",
    }
    training_root_names = {
        "trainingsamples",
        "training",
    }

    root_children = sorted(
        [path for path in dataset_root.iterdir() if path.is_dir()]
    )

    for child in root_children:
        child_key = normalized_folder_name(child.name)

        # ----------------------------------------------------
        # Original testing sounds
        # ----------------------------------------------------
        if child_key in special_original_names:
            for audio_path in sorted(child.rglob("*")):
                if not is_audio_file(audio_path, extensions):
                    continue

                records.append(
                    make_record(
                        path=audio_path,
                        sound_id=audio_path.stem,
                        stim_type="original",
                        alpha=None,
                        sound_type="testing",
                    )
                )
            continue

        # ----------------------------------------------------
        # Training samples
        # ----------------------------------------------------
        if child_key in training_root_names:
            for prompt_dir in sorted(
                [path for path in child.iterdir() if path.is_dir()]
            ):
                prompt_key = normalized_folder_name(prompt_dir.name)

                if "angry" in prompt_key:
                    stim_type = "prompt_angry"
                elif "calm" in prompt_key:
                    stim_type = "prompt_calm"
                else:
                    stim_type = prompt_dir.name
                    warnings.append(
                        f"Unknown training prompt folder {prompt_dir}; "
                        f"using stimType={stim_type!r}."
                    )

                for audio_path in sorted(prompt_dir.rglob("*")):
                    if not is_audio_file(audio_path, extensions):
                        continue

                    records.append(
                        make_record(
                            path=audio_path,
                            sound_id=audio_path.stem,
                            stim_type=stim_type,
                            alpha=None,
                            sound_type="training",
                        )
                    )
            continue

        # ----------------------------------------------------
        # Regular material folders
        # ----------------------------------------------------
        material = child.name

        lora_dir = None
        prompt_dir = None

        for subdir in child.iterdir():
            if not subdir.is_dir():
                continue

            subdir_key = normalized_folder_name(subdir.name)

            if subdir_key == "loraslider":
                lora_dir = subdir
            elif subdir_key == "promptonly":
                prompt_dir = subdir

        if lora_dir is None:
            warnings.append(
                f"Material folder {child} has no lora_slider subfolder."
            )
        else:
            for audio_path in sorted(lora_dir.rglob("*")):
                if not is_audio_file(audio_path, extensions):
                    continue

                try:
                    alpha = parse_alpha_from_filename(audio_path)
                except ValueError as exc:
                    warnings.append(str(exc))
                    continue

                records.append(
                    make_record(
                        path=audio_path,
                        sound_id=material,
                        stim_type="slider",
                        alpha=alpha,
                        sound_type="testing",
                    )
                )

        if prompt_dir is None:
            warnings.append(
                f"Material folder {child} has no prompt_only subfolder."
            )
        else:
            for audio_path in sorted(prompt_dir.rglob("*")):
                if not is_audio_file(audio_path, extensions):
                    continue

                filename_key = normalized_folder_name(audio_path.stem)

                if filename_key == "positivepromptonly":
                    stim_type = positive_prompt_label
                elif filename_key == "negativepromptonly":
                    stim_type = negative_prompt_label
                else:
                    warnings.append(
                        f"Unexpected prompt-only filename {audio_path}; "
                        "expected positive_prompt_only.wav or "
                        "negative_prompt_only.wav. File skipped."
                    )
                    continue

                records.append(
                    make_record(
                        path=audio_path,
                        sound_id=material,
                        stim_type=stim_type,
                        alpha=None,
                        sound_type="testing",
                    )
                )

    if warnings:
        print("\nDiscovery warnings:")
        for warning in warnings:
            print(f"  [WARN] {warning}")

    metadata_df = pd.DataFrame.from_records(
        records,
        columns=[
            "path",
            "filename",
            "sound_id",
            "stimType",
            "alpha",
            "soundType",
        ],
    )

    if metadata_df.empty:
        raise RuntimeError(
            f"No valid audio files were discovered under {dataset_root}"
        )

    return metadata_df


# ============================================================
# RMS-MATCHED STUDY DATASET
# ============================================================

STUDY_DIR = "rms_matched_10s_edits_v1"
STUDY_FAMILIES = {
    "test_plugin_edits": "plugin",
    "test_plugin_turchet_centers_edits": "plugin_turchet_center",
    "test_yt_edits": "youtube",
    "yt_edit+residual": "youtube+residual",
}


def discover_study(originals_root: Path, manifest: Path, extensions: List[str]) -> pd.DataFrame:
    """Use the RMS manifest to identify each edit and its exact reference."""
    levels = json.loads(manifest.read_text(encoding="utf-8"))
    records = []
    originals = {}
    edit_paths = set()

    def relative_path(value: str) -> Path:
        prefix = "/static/stimulis/"
        if not value.startswith(prefix):
            raise ValueError(f"Invalid stimulus path in {manifest}: {value!r}")
        path = Path(value[len(prefix):])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid stimulus path in {manifest}: {value!r}")
        return path

    for edit_key, entry in sorted(levels.items()):
        edit = relative_path(edit_key)
        if len(edit.parts) < 3 or edit.parts[0] != STUDY_DIR:
            raise ValueError(f"Unexpected edit path in {manifest}: {edit}")
        if edit.suffix.lower() not in extensions:
            continue
        reference = relative_path(entry["reference"])
        audio_path = manifest.parent.joinpath(*edit.parts[1:])
        if not audio_path.is_file():
            # Jean Zay stages most edit families flat, with separate YouTube edits.
            audio_path = manifest.parent / edit.name
        if not audio_path.is_file():
            raise FileNotFoundError(f"Edit listed in {manifest} is missing: {edit}")
        if audio_path in edit_paths:
            raise ValueError(f"Multiple manifest edits resolve to {audio_path}. Preserve their family folders.")
        edit_paths.add(audio_path)
        family = STUDY_FAMILIES.get(edit.parts[1], edit.parts[1])
        originals.setdefault(reference, set()).add(family)
        row = make_record(
            audio_path, reference.stem, family, parse_alpha_from_filename(edit), "testing"
        )
        row.update(file_role="edit", stimulus_family=family, relative_path=edit.as_posix(),
                   original_relative_path=reference.as_posix())
        records.append(row)

    if not records:
        raise RuntimeError(f"No matching study edits listed in {manifest}")

    missing = [originals_root / reference for reference in sorted(originals)
               if not (originals_root / reference).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} study originals missing under {originals_root}. "
                                f"First missing: {missing[0]}")
    for reference, families in sorted(originals.items()):
        row = make_record(originals_root / reference, reference.stem, "original", None, "testing")
        row.update(file_role="original", stimulus_family="|".join(sorted(families)),
                   relative_path=reference.as_posix(), original_relative_path=reference.as_posix())
        records.append(row)

    return pd.DataFrame.from_records(records)


# ============================================================
# CLAP + PCA + GMM SCORER
# ============================================================

class ClapGMMScorer:
    def __init__(
        self,
        clap_model_path: str,
        pca_path: str,
        gmm_path: str,
        device: str,
        local_files_only: bool,
        max_audio_seconds: Optional[float] = None,
    ):
        self.device = torch.device(device)

        self.max_audio_seconds = max_audio_seconds
        self.feature_extractor = ClapFeatureExtractor.from_pretrained(
            clap_model_path,
            local_files_only=local_files_only,
        )
        self.model = ClapModel.from_pretrained(
            clap_model_path,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

        with open(pca_path, "rb") as file:
            self.pca = pickle.load(file)

        with open(gmm_path, "rb") as file:
            self.gmm = pickle.load(file)

        self.target_sr = int(
            self.feature_extractor.sampling_rate
        )
        self.pca_dim = int(
            getattr(
                self.pca,
                "n_components_",
                getattr(self.pca, "n_components", -1),
            )
        )

    def _load_for_clap(self, path: Path) -> np.ndarray:
        with sf.SoundFile(path) as audio:
            sample_rate = audio.samplerate
            frames = -1 if self.max_audio_seconds is None else round(sample_rate * self.max_audio_seconds)
            wav = audio.read(frames=frames, always_2d=False)

        if getattr(wav, "ndim", 1) == 2:
            wav = wav.mean(axis=1)

        wav = wav.astype(np.float32)

        if wav.size == 0:
            raise ValueError(f"Empty audio: {path}")

        if not np.all(np.isfinite(wav)):
            raise ValueError(f"Audio contains NaN or Inf values: {path}")

        peak = float(np.max(np.abs(wav)))
        if peak > 1.0:
            wav = wav / peak

        if sample_rate != self.target_sr:
            wav = librosa.resample(
                wav,
                orig_sr=sample_rate,
                target_sr=self.target_sr,
            )

        return wav.astype(np.float32)

    @torch.no_grad()
    def embed_files(
        self,
        paths: List[Path],
        batch_size: int = 16,
    ) -> Tuple[np.ndarray, List[Path], List[Tuple[Path, str]]]:
        all_embeddings = []
        kept_paths = []
        failures = []

        for start in tqdm(
            range(0, len(paths), batch_size),
            desc="CLAP embedding batches",
        ):
            batch_paths = paths[start:start + batch_size]

            audios = []
            valid_paths = []

            for path in batch_paths:
                try:
                    audios.append(self._load_for_clap(path))
                    valid_paths.append(path)
                except Exception as exc:
                    failures.append((path, str(exc)))
                    print(f"[WARN] skipping {path}: {exc}")

            if not audios:
                continue

            inputs = self.feature_extractor(
                audios,
                sampling_rate=self.target_sr,
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            embeddings = self.model.get_audio_features(**inputs)
            if not isinstance(embeddings, torch.Tensor):
                embeddings = embeddings.pooler_output
            embeddings = torch.nn.functional.normalize(
                embeddings,
                dim=-1,
            )

            all_embeddings.append(embeddings.cpu().numpy())
            kept_paths.extend(valid_paths)

        if not all_embeddings:
            return (
                np.empty((0, 0), dtype=np.float32),
                [],
                failures,
            )

        return (
            np.concatenate(all_embeddings, axis=0),
            kept_paths,
            failures,
        )

    def score_files(
        self,
        paths: List[Path],
        batch_size: int = 16,
    ) -> Tuple[pd.DataFrame, List[Tuple[Path, str]]]:
        embeddings, kept_paths, failures = self.embed_files(
            paths,
            batch_size=batch_size,
        )

        if len(kept_paths) == 0:
            empty = pd.DataFrame(
                columns=[
                    "path",
                    "log_likelihood",
                    "avg_log_likelihood",
                ]
            )
            return empty, failures

        projected = self.pca.transform(embeddings)
        log_likelihood = self.gmm.score_samples(projected)

        scores = pd.DataFrame(
            {
                "path": [str(path) for path in kept_paths],
                "log_likelihood": log_likelihood,
                "avg_log_likelihood": (
                    log_likelihood / projected.shape[1]
                ),
            }
        )

        return scores, failures


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / args.output_csv_name
    config_path = output_dir / "config.json"
    failures_csv = output_dir / "failed_audio_files.csv"

    if output_csv.exists() and not args.overwrite_scores:
        raise FileExistsError(
            f"Output already exists: {output_csv}\n"
            "Use --overwrite_scores to replace it."
        )

    manifest = dataset_root / STUDY_DIR / "levels.json"
    if (dataset_root / "levels.json").is_file() or dataset_root.name == STUDY_DIR:
        manifest = dataset_root / "levels.json"
    study_mode = dataset_root.name == STUDY_DIR or manifest.is_file()
    if study_mode:
        originals_root = (Path(args.originals_root).expanduser().resolve()
                          if args.originals_root else manifest.parent.parent)
        metadata_df = discover_study(originals_root, manifest, [ext.lower() for ext in args.extensions])
    else:
        metadata_df = discover_dataset(
            dataset_root=dataset_root,
            extensions=args.extensions,
            positive_prompt_label=args.positive_prompt_label,
            negative_prompt_label=args.negative_prompt_label,
        )

    if args.max_files is not None:
        metadata_df = metadata_df.iloc[:args.max_files].copy()

    print("\nDiscovered files by category:")
    print(
        metadata_df.groupby(
            ["soundType", "stimType"],
            dropna=False,
        )
        .size()
        .rename("n")
        .to_string()
    )
    print(f"\nTotal files to score: {len(metadata_df)}")

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)

    scorer = ClapGMMScorer(
        clap_model_path=args.clap_model_path,
        pca_path=args.pca_path,
        gmm_path=args.gmm_path,
        device=args.device,
        local_files_only=args.clap_local_files_only,
        max_audio_seconds=10.0 if study_mode else None,
    )

    paths = [Path(path) for path in metadata_df["path"]]

    score_df, failures = scorer.score_files(
        paths,
        batch_size=args.clap_batch_size,
    )

    result_df = metadata_df.merge(
        score_df,
        on="path",
        how="inner",
        validate="one_to_one",
    )

    columns = ["sound_id", "stimType", "alpha", "soundType", "log_likelihood"]
    if study_mode:
        columns += ["file_role", "stimulus_family", "filename", "relative_path",
                    "original_relative_path", "avg_log_likelihood"]
    result_df = result_df[columns].copy()

    result_df = result_df.sort_values(
        by=["soundType", "sound_id", "stimType", "alpha"],
        na_position="last",
    ).reset_index(drop=True)

    result_df.to_csv(output_csv, index=False)

    if failures:
        pd.DataFrame(
            failures,
            columns=["path", "error"],
        ).to_csv(failures_csv, index=False)

    summary = {
        "dataset_root": str(dataset_root),
        "n_discovered": int(len(metadata_df)),
        "n_scored": int(len(result_df)),
        "n_failed": int(len(failures)),
        "pca_dim": scorer.pca_dim,
        "stimType_counts": {
            str(key): int(value)
            for key, value in result_df["stimType"]
            .value_counts(dropna=False)
            .items()
        },
        "soundType_counts": {
            str(key): int(value)
            for key, value in result_df["soundType"]
            .value_counts(dropna=False)
            .items()
        },
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nSaved:")
    print(f"  Scores:  {output_csv}")
    print(f"  Config:  {config_path}")
    print(f"  Summary: {summary_path}")

    if failures:
        print(f"  Failures: {failures_csv}")

    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
