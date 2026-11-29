from __future__ import annotations

from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple


DOMAINS = ("negative", "neutral", "positive")


def pair_key(path: Path) -> str:
    """Identity key = everything before the first underscore."""
    return path.stem.split("_", 1)[0]


def _wav_map(folder: Path, suffix: str = "") -> Dict[str, Path]:
    """
    Map AudioSet/YouTube identity -> WAV.

    Naming convention:

        neutral:
            <ID>.wav

        edited domains:
            <ID>_tranquil.wav
            <ID>_maniacal.wav

    IDs themselves may contain underscores and hyphens, so we NEVER
    split the filename on "_". We only remove a known suffix from
    the END of the filename.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {folder}")

    result = {}

    for path in sorted(folder.glob("*.wav")):
        stem = path.stem

        if suffix:
            expected_suffix = f"_{suffix}"

            if not stem.endswith(expected_suffix):
                raise RuntimeError(
                    f"Unexpected filename in {folder}: {path.name}\n"
                    f"Expected it to end with '{expected_suffix}.wav'."
                )

            key = stem[:-len(expected_suffix)]

        else:
            # Neutral files are simply <ID>.wav
            key = stem

        if not key:
            raise RuntimeError(
                f"Could not extract identity from {path.name}"
            )

        if key in result:
            raise RuntimeError(
                f"Duplicate identity '{key}' in {folder}:\n"
                f"  {result[key].name}\n"
                f"  {path.name}"
            )

        result[key] = path

    return result


def load_three_domain_dataset(
    dataset_root: str | Path,
    negative_dir: str = "negative",
    neutral_dir: str = "neutral",
    positive_dir: str = "positive",
    val_fraction: float = 0.1,
    seed: int = 0,
    require_complete_triplets: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """
    Expected layout:

        root/
          negative/*.wav
          neutral/*.wav
          positive/*.wav

    Files are matched by the substring before the first underscore.
    Example: foo_calm.wav, foo_original.wav, foo_angry.wav -> key 'foo'.

    The train/validation split is performed by identity key, so an identity can
    never leak between train and validation.
    """
    root = Path(dataset_root)
    maps = {
        "negative": _wav_map(root / negative_dir, "tranquil"),
        "neutral": _wav_map(root / neutral_dir),
        "positive": _wav_map(root / positive_dir, "maniacal"),
    }

    key_sets = {d: set(m) for d, m in maps.items()}
    common = set.intersection(*key_sets.values())

    if require_complete_triplets:
        keys = sorted(common)
        for domain in DOMAINS:
            missing = sorted(set.union(*key_sets.values()) - key_sets[domain])
            if missing:
                print(f"[WARN] {domain}: {len(missing)} identities missing a WAV")
    else:
        keys = sorted(set.union(*key_sets.values()))

    if not keys:
        raise RuntimeError("No matched identities were found across the three folders.")

    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = int(round(len(keys) * val_fraction))
    if val_fraction > 0 and len(keys) > 1:
        n_val = max(1, n_val)
    n_val = min(n_val, max(len(keys) - 1, 0))

    val_keys = set(keys[:n_val])
    train_keys = set(keys[n_val:])

    def build(which: set[str]) -> List[dict]:
        rows = []
        for key in sorted(which):
            row = {"key": key}
            complete = True
            for domain in DOMAINS:
                p = maps[domain].get(key)
                row[f"{domain}_path"] = None if p is None else str(p)
                complete &= p is not None
            if complete or not require_complete_triplets:
                rows.append(row)
        return rows

    train = build(train_keys)
    val = build(val_keys)
    print(f"[DATA] matched identities: {len(keys)} | train={len(train)} | val={len(val)}")
    return train, val


def limit_identities(rows: List[dict], max_items: Optional[int]) -> List[dict]:
    return list(rows if max_items is None else rows[:max_items])


def make_paired_bipolar_samples(rows: List[dict]) -> List[dict]:
    """One signed adapter: negative <-> positive. Neutral is not needed by this loss."""
    samples = []
    for r in rows:
        samples += [
            {"key": r["key"], "source_path": r["negative_path"], "target_path": r["positive_path"],
             "source_domain": "negative", "target_domain": "positive", "direction": +1, "paired": True},
            {"key": r["key"], "source_path": r["positive_path"], "target_path": r["negative_path"],
             "source_domain": "positive", "target_domain": "negative", "direction": -1, "paired": True},
        ]
    return samples


def make_paired_axis_samples(rows: List[dict], negative_endpoint: str, positive_endpoint: str) -> List[dict]:
    """Build bidirectional paired samples for any adjacent or non-adjacent axis."""
    if negative_endpoint not in DOMAINS or positive_endpoint not in DOMAINS:
        raise ValueError(f"Endpoints must be in {DOMAINS}")
    samples = []
    for r in rows:
        neg = r[f"{negative_endpoint}_path"]
        pos = r[f"{positive_endpoint}_path"]
        samples += [
            {"key": r["key"], "source_path": neg, "target_path": pos,
             "source_domain": negative_endpoint, "target_domain": positive_endpoint,
             "direction": +1, "paired": True},
            {"key": r["key"], "source_path": pos, "target_path": neg,
             "source_domain": positive_endpoint, "target_domain": negative_endpoint,
             "direction": -1, "paired": True},
        ]
    return samples


def make_unpaired_bipolar_samples(rows: List[dict]) -> List[dict]:
    """
    Legacy-style unpaired prompt-teacher samples.
    Negative examples are trained toward +1; positive examples toward -1,
    matching the previous prompt regime's convention.
    """
    samples = []
    for r in rows:
        samples.append({"key": r["key"], "source_path": r["negative_path"], "target_path": None,
                        "source_domain": "negative", "target_domain": "positive", "direction": +1, "paired": False})
        samples.append({"key": r["key"], "source_path": r["positive_path"], "target_path": None,
                        "source_domain": "positive", "target_domain": "negative", "direction": -1, "paired": False})
    return samples


def make_unpaired_axis_samples(
    rows: List[dict],
    negative_endpoint: str,
    positive_endpoint: str,
) -> List[dict]:
    """
    Build prompt-teacher samples for an axis without using cross-domain pairs.

    Each endpoint WAV is used only as a source example:
      negative endpoint -> direction +1
      positive endpoint -> direction -1

    There is deliberately no target_path, so no paired-audio supervision is
    possible in this regime.
    """
    if negative_endpoint not in DOMAINS or positive_endpoint not in DOMAINS:
        raise ValueError(f"Endpoints must be in {DOMAINS}")

    samples = []
    for r in rows:
        neg = r[f"{negative_endpoint}_path"]
        pos = r[f"{positive_endpoint}_path"]
        if neg is not None:
            samples.append({
                "key": r["key"],
                "source_path": neg,
                "target_path": None,
                "source_domain": negative_endpoint,
                "target_domain": positive_endpoint,
                "direction": +1,
                "paired": False,
            })
        if pos is not None:
            samples.append({
                "key": r["key"],
                "source_path": pos,
                "target_path": None,
                "source_domain": positive_endpoint,
                "target_domain": negative_endpoint,
                "direction": -1,
                "paired": False,
            })
    return samples


# Public compatibility exports for the historical adjective/instrument trainers.
from .dataset_legacy import (
    EMOTION_ALL_ADJECTIVES,
    EMOTION_ANGRY_ADJECTIVES,
    EMOTION_CALM_ADJECTIVES,
    SegmentConfig,
    _build_file_map_by_key,
    _collect_emotion_adjective_items,
    _default_pair_key,
    _emotion_adjective_base_key,
    _split_paths_train_val,
    audition_paired_segments,
    build_dataset_pairs,
    build_dataset_unpaired,
    build_emotion_adjective_dataset_unpaired,
    build_emotion_dataset_paired,
    build_paired_dataset,
    build_song_pairs,
    build_surface_dataset_unpaired,
    list_paired_segment_paths,
    make_bidirectional_samples,
    make_emotion_adjective_directional_samples,
    make_surface_unpaired_directional_samples,
    make_unpaired_directional_samples
)
