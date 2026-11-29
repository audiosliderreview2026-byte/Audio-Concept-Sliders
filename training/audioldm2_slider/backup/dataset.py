from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, List, Optional

import soundfile as sf


from .utils import (
    apply_offset,
    load_mono_audio,
    peak_normalize,
    save_wav,
    split_into_segments,
    trim_leading_silence,
)


@dataclass
class SegmentConfig:
    target_sr: int = 16000
    segment_duration: float = 10.0
    trim_silence: bool = True
    silence_top_db: float = 40.0
    silence_pre_margin: float = 0.2
    offset_piano: float = 0.0
    offset_guitar: float = 0.0


def build_paired_dataset(
    piano_path,
    guitar_path,
    output_root="dataset",
    song_name="song",
    config: Optional[SegmentConfig] = None,
):
    config = SegmentConfig() if config is None else config

    piano_wav, sr = load_mono_audio(piano_path, target_sr=config.target_sr)
    guitar_wav, _ = load_mono_audio(guitar_path, target_sr=config.target_sr)

    if config.trim_silence:
        piano_wav = trim_leading_silence(
            piano_wav, sr, top_db=config.silence_top_db, pre_margin=config.silence_pre_margin
        )
        guitar_wav = trim_leading_silence(
            guitar_wav, sr, top_db=config.silence_top_db, pre_margin=config.silence_pre_margin
        )

    piano_wav = apply_offset(piano_wav, config.offset_piano, sr)
    guitar_wav = apply_offset(guitar_wav, config.offset_guitar, sr)

    min_len = min(len(piano_wav), len(guitar_wav))
    piano_wav = piano_wav[:min_len]
    guitar_wav = guitar_wav[:min_len]

    piano_segs = split_into_segments(piano_wav, sr, config.segment_duration)
    guitar_segs = split_into_segments(guitar_wav, sr, config.segment_duration)
    n = min(len(piano_segs), len(guitar_segs))

    base = Path(output_root) / song_name
    piano_dir = base / "piano"
    guitar_dir = base / "guitar"
    piano_dir.mkdir(parents=True, exist_ok=True)
    guitar_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        save_wav(piano_dir / f"seg_{i:04d}.wav", piano_segs[i], sr)
        save_wav(guitar_dir / f"seg_{i:04d}.wav", guitar_segs[i], sr)

    return {
        "song_name": song_name,
        "n_segments": n,
        "output_dir": str(base),
        "piano_dir": str(piano_dir),
        "guitar_dir": str(guitar_dir),
    }


def list_paired_segment_paths(dataset_root, song_name):
    base = Path(dataset_root) / song_name
    piano_dir = base / "piano"
    guitar_dir = base / "guitar"

    piano_files = sorted(piano_dir.glob("seg_*.wav"))
    guitar_files = sorted(guitar_dir.glob("seg_*.wav"))

    piano_map = {p.name: p for p in piano_files}
    guitar_map = {p.name: p for p in guitar_files}
    common_names = sorted(set(piano_map.keys()) & set(guitar_map.keys()))
    return [(piano_map[name], guitar_map[name]) for name in common_names]


def audition_paired_segments(dataset_root, song_name, indices=None, n_random: int = 3, seed: int = 0):
    pairs = list_paired_segment_paths(dataset_root, song_name)
    if len(pairs) == 0:
        print("No paired segments found.")
        return

    if indices is None:
        rng = random.Random(seed)
        all_idx = list(range(len(pairs)))
        rng.shuffle(all_idx)
        indices = sorted(all_idx[:min(n_random, len(pairs))])

    print(f"Found {len(pairs)} paired segments for song '{song_name}'.")
    print("Testing indices:", indices)

    for idx in indices:
        piano_path, guitar_path = pairs[idx]
        piano_wav, piano_sr = sf.read(str(piano_path), always_2d=False)
        guitar_wav, guitar_sr = sf.read(str(guitar_path), always_2d=False)
        if getattr(piano_wav, "ndim", 1) == 2:
            piano_wav = piano_wav.mean(axis=1)
        if getattr(guitar_wav, "ndim", 1) == 2:
            guitar_wav = guitar_wav.mean(axis=1)

        print("\n" + "=" * 70)
        print(f"Segment index: {idx}")
        print("Piano :", piano_path.name)
        print("Guitar:", guitar_path.name)
        print("\nPiano")
        display(Audio(peak_normalize(piano_wav), rate=piano_sr))
        print("Guitar")
        display(Audio(peak_normalize(guitar_wav), rate=guitar_sr))


def build_song_pairs(dataset_root: Path, song_name: str):
    song_dir = dataset_root / song_name
    piano_dir = song_dir / "piano"
    guitar_dir = song_dir / "guitar"

    piano_files = sorted(piano_dir.glob("seg_*.wav"))
    guitar_files = sorted(guitar_dir.glob("seg_*.wav"))

    piano_map = {p.name: p for p in piano_files}
    guitar_map = {p.name: p for p in guitar_files}

    common = sorted(set(piano_map.keys()) & set(guitar_map.keys()))
    pairs = []
    for name in common:
        pairs.append({
            "song": song_name,
            "segment": name,
            "piano": str(piano_map[name]),
            "guitar": str(guitar_map[name]),
        })
    return pairs


def build_dataset_pairs(dataset_root: Path, song_names, max_pairs=None):
    pairs = []
    for song in song_names:
        pairs.extend(build_song_pairs(dataset_root, song))
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def make_bidirectional_samples(pairs):
    samples = []
    for item in pairs:
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["guitar"],
            "target_path": item["piano"],
            "direction": +1,
            "source_domain": "guitar",
            "target_domain": "piano",
        })
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["piano"],
            "target_path": item["guitar"],
            "direction": -1,
            "source_domain": "piano",
            "target_domain": "guitar",
        })
    return samples


def build_dataset_unpaired(dataset_root: Path, song_names, max_items_per_domain=None):
    piano_items = []
    guitar_items = []

    for song in song_names:
        song_dir = dataset_root / song
        piano_dir = song_dir / "piano"
        guitar_dir = song_dir / "guitar"

        piano_files = sorted(piano_dir.glob("seg_*.wav"))
        guitar_files = sorted(guitar_dir.glob("seg_*.wav"))

        for p in piano_files:
            piano_items.append({
                "song": song,
                "segment": p.name,
                "domain": "piano",
                "path": str(p),
            })

        for p in guitar_files:
            guitar_items.append({
                "song": song,
                "segment": p.name,
                "domain": "guitar",
                "path": str(p),
            })

    if max_items_per_domain is not None:
        piano_items = piano_items[:max_items_per_domain]
        guitar_items = guitar_items[:max_items_per_domain]

    return {
        "piano": piano_items,
        "guitar": guitar_items,
    }


def make_unpaired_directional_samples(unpaired_items: Dict[str, List[dict]]):
    samples = []

    for item in unpaired_items.get("guitar", []):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": +1,
            "source_domain": "guitar",
            "target_domain": "piano",
            "paired": False,
        })

    for item in unpaired_items.get("piano", []):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": -1,
            "source_domain": "piano",
            "target_domain": "guitar",
            "paired": False,
        })

    return samples


# ============================================================================
# NEW: surface dataset helpers
# ============================================================================

def _split_paths_train_val(paths, val_fraction: float = 0.1, seed: int = 0):
    paths = list(paths)
    rng = random.Random(seed)
    rng.shuffle(paths)

    if len(paths) == 0:
        return [], []

    n_val = int(round(len(paths) * val_fraction))
    if val_fraction > 0.0 and len(paths) > 1:
        n_val = max(1, n_val)

    n_val = min(n_val, len(paths))
    val_paths = sorted(paths[:n_val])
    train_paths = sorted(paths[n_val:])
    return train_paths, val_paths


def build_surface_dataset_unpaired(
    dataset_root: Path,
    split: str = "train",
    negative_domain: str = "leaves",
    positive_domain: str = "wooden_stairs_up",
    max_items_per_domain=None,
    val_fraction: float = 0.1,
    split_seed: int = 0,
):
    """
    Build an unpaired 2-domain dataset directly from:

        dataset_root/
          leaves/
            *.wav
          wooden_stairs_up/
            *.wav

    split must be "train" or "val".
    """

    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    neg_dir = Path(dataset_root) / negative_domain
    pos_dir = Path(dataset_root) / positive_domain

    neg_files = sorted(neg_dir.glob("*.wav"))
    pos_files = sorted(pos_dir.glob("*.wav"))

    neg_train, neg_val = _split_paths_train_val(neg_files, val_fraction=val_fraction, seed=split_seed)
    pos_train, pos_val = _split_paths_train_val(pos_files, val_fraction=val_fraction, seed=split_seed)

    neg_selected = neg_train if split == "train" else neg_val
    pos_selected = pos_train if split == "train" else pos_val

    if max_items_per_domain is not None:
        neg_selected = neg_selected[:max_items_per_domain]
        pos_selected = pos_selected[:max_items_per_domain]

    neg_items = []
    for p in neg_selected:
        neg_items.append({
            "song": "surface_dataset",
            "segment": p.name,
            "domain": negative_domain,
            "path": str(p),
        })

    pos_items = []
    for p in pos_selected:
        pos_items.append({
            "song": "surface_dataset",
            "segment": p.name,
            "domain": positive_domain,
            "path": str(p),
        })

    return {
        negative_domain: neg_items,
        positive_domain: pos_items,
    }


def make_surface_unpaired_directional_samples(
    unpaired_items: Dict[str, List[dict]],
    negative_domain: str = "leaves",
    positive_domain: str = "wooden_stairs_up",
):
    """
    Positive direction (+1): negative -> positive
        leaves -> wooden_stairs_up

    Negative direction (-1): positive -> negative
        wooden_stairs_up -> leaves
    """
    samples = []

    for item in unpaired_items.get(negative_domain, []):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": +1,
            "source_domain": negative_domain,
            "target_domain": positive_domain,
            "paired": False,
        })

    for item in unpaired_items.get(positive_domain, []):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": -1,
            "source_domain": positive_domain,
            "target_domain": negative_domain,
            "paired": False,
        })

    return samples


# ============================================================================
# NEW: emotion paired dataset (angry vs calm)
# ============================================================================

from typing import Callable


def _default_pair_key(path: Path) -> str:
    stem = path.stem

    for suffix in [
        "_edited_angry2",
        "_edited_calm2",
        "_angry2",
        "_calm2",
        "_angry",
        "_calm",
    ]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]

    return stem


def _build_file_map_by_key(
    files: List[Path],
    key_fn: Callable[[Path], str],
    domain_name: str,
) -> Dict[str, Path]:
    out = {}
    duplicates = {}

    for p in files:
        key = key_fn(p)
        if key in out:
            duplicates.setdefault(key, [out[key]]).append(p)
        else:
            out[key] = p

    if duplicates:
        msg = "\n".join(
            f"{k}: {[x.name for x in paths]}"
            for k, paths in duplicates.items()
        )
        raise RuntimeError(
            f"Duplicate pairing keys found in domain {domain_name!r}:\n{msg}"
        )

    return out


def build_emotion_dataset_paired(
    dataset_root: Path,
    split: str = "train",
    negative_domain: str = "calm_footsteps",
    positive_domain: str = "angry_footsteps",
    max_pairs=None,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    pair_key_fn: Optional[Callable[[Path], str]] = None,
):
    """
    Build a paired emotion dataset from:

        dataset_root/
          calm_footsteps/
            id_edited_calm2.wav
          angry_footsteps/
            id_edited_angry2.wav

    By default, files are paired using everything before the first underscore.

    Example:
        000123_edited_angry2.wav
        000123_edited_calm2.wav

    are paired with key "000123".
    """

    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    pair_key_fn = _default_pair_key if pair_key_fn is None else pair_key_fn

    dataset_root = Path(dataset_root)
    neg_dir = dataset_root / negative_domain
    pos_dir = dataset_root / positive_domain

    neg_files = sorted(neg_dir.glob("*.wav"))
    pos_files = sorted(pos_dir.glob("*.wav"))

    if len(neg_files) == 0:
        raise RuntimeError(f"No wav files found in negative domain: {neg_dir}")
    if len(pos_files) == 0:
        raise RuntimeError(f"No wav files found in positive domain: {pos_dir}")

    neg_map = _build_file_map_by_key(neg_files, pair_key_fn, negative_domain)
    pos_map = _build_file_map_by_key(pos_files, pair_key_fn, positive_domain)

    common_keys = sorted(set(neg_map.keys()) & set(pos_map.keys()))

    if len(common_keys) == 0:
        example_neg = neg_files[0].name if neg_files else "N/A"
        example_pos = pos_files[0].name if pos_files else "N/A"
        raise RuntimeError(
            "No matching pairing keys between emotion domains.\n"
            f"Example negative file: {example_neg} -> key {pair_key_fn(neg_files[0]) if neg_files else 'N/A'}\n"
            f"Example positive file: {example_pos} -> key {pair_key_fn(pos_files[0]) if pos_files else 'N/A'}"
        )

    missing_in_pos = sorted(set(neg_map.keys()) - set(pos_map.keys()))
    missing_in_neg = sorted(set(pos_map.keys()) - set(neg_map.keys()))

    if missing_in_pos:
        print(f"Warning: {len(missing_in_pos)} negative-domain files have no positive match.")
    if missing_in_neg:
        print(f"Warning: {len(missing_in_neg)} positive-domain files have no negative match.")

    rng = random.Random(split_seed)
    rng.shuffle(common_keys)

    n_val = int(round(len(common_keys) * val_fraction))
    if val_fraction > 0.0 and len(common_keys) > 1:
        n_val = max(1, n_val)

    val_keys = sorted(common_keys[:n_val])
    train_keys = sorted(common_keys[n_val:])

    selected = train_keys if split == "train" else val_keys

    if max_pairs is not None:
        selected = selected[:max_pairs]

    pairs = []
    for key in selected:
        pairs.append({
            "song": "emotion_dataset",
            "segment": key,
            "piano": str(pos_map[key]),    # positive domain: angry
            "guitar": str(neg_map[key]),   # negative domain: calm
            "positive_path": str(pos_map[key]),
            "negative_path": str(neg_map[key]),
            "positive_domain": positive_domain,
            "negative_domain": negative_domain,
        })

    return pairs




# ============================================================================
# Emotion adjective dataset
#
# Expected structure:
#
# dataset_root/
#   calm/
#       soft/*.wav
#       gentle/*.wav
#       ...
#   angry/
#       violent/*.wav
#       angry/*.wav
#       ...
#
# ============================================================================


EMOTION_CALM_ADJECTIVES = [
    "soft",
    "gentle",
    "steady",
    "mellow",
    "soothing",
    "relaxed",
    "calm",
    "tranquil",
    "pleasant",
    "easygoing",
]

EMOTION_ANGRY_ADJECTIVES = [
    "violent",
    "angry",
    "ferocious",
    "aggressive",
    "crazed",
    "maniacal",
    "explosive",
    "panicky",
    "shrill",
    "rushed",
]

EMOTION_ALL_ADJECTIVES = (
    EMOTION_CALM_ADJECTIVES
    + EMOTION_ANGRY_ADJECTIVES
)


def _emotion_adjective_base_key(
    path: Path,
    adjective: str,
) -> str:
    """
    Recover the identity of the original base sound.

    Example:
        abc123_panicky.wav -> abc123
        abc123_soft.wav    -> abc123

    This is used to make the train/val split at the BASE-SOUND level,
    preventing different adjective versions of the same original sound
    from appearing in both train and validation.
    """

    stem = path.stem
    suffix = f"_{adjective}"

    if stem.endswith(suffix):
        return stem[:-len(suffix)]

    # Fallback: if naming differs, keep the whole stem.
    return stem


def _collect_emotion_adjective_items(
    dataset_root: Path,
    pole: str,
    adjectives: List[str],
):
    items = []

    pole_dir = Path(dataset_root) / pole

    if not pole_dir.is_dir():
        raise RuntimeError(
            f"Emotion adjective pole directory does not exist: {pole_dir}"
        )

    for adjective in adjectives:
        adjective_dir = pole_dir / adjective

        if not adjective_dir.is_dir():
            raise RuntimeError(
                f"Requested adjective directory does not exist: "
                f"{adjective_dir}"
            )

        files = sorted(adjective_dir.glob("*.wav"))

        if len(files) == 0:
            raise RuntimeError(
                f"No wav files found for adjective "
                f"{adjective!r}: {adjective_dir}"
            )

        for p in files:
            items.append({
                "song": "emotion_adjective_dataset",
                "segment": p.name,
                "domain": pole,
                "adjective": adjective,
                "base_key": _emotion_adjective_base_key(
                    p,
                    adjective,
                ),
                "path": str(p),
            })

    return items


def build_emotion_adjective_dataset_unpaired(
    dataset_root: Path,
    split: str = "train",
    negative_domain: str = "calm",
    positive_domain: str = "angry",
    adjectives: Optional[List[str]] = None,
    max_items_per_domain=None,
    val_fraction: float = 0.1,
    split_seed: int = 0,
):
    """
    Build the adjective-based emotion dataset.

    Expected structure:

        dataset_root/
          calm/
            soft/*.wav
            gentle/*.wav
            ...
          angry/
            violent/*.wav
            angry/*.wav
            ...

    Parameters
    ----------
    adjectives:
        Optional subset of adjectives to use.

        If None, all 20 adjectives are used.

        Example:
            [
                "soft",
                "gentle",
                "relaxed",
                "violent",
                "angry",
                "aggressive",
            ]

    Important
    ---------
    Train/validation splitting is performed using the ORIGINAL BASE
    SOUND identity, rather than individual edited files.

    Therefore if base sound "foo" is assigned to validation, ALL
    selected versions of foo remain in validation:

        foo_soft.wav
        foo_gentle.wav
        foo_angry.wav
        foo_violent.wav
        ...

    This avoids leakage between train and validation.
    """

    if split not in {"train", "val"}:
        raise ValueError(
            f"split must be 'train' or 'val', got {split!r}"
        )

    dataset_root = Path(dataset_root)

    # -------------------------------------------------------------
    # Determine adjectives
    # -------------------------------------------------------------

    if adjectives is None:
        selected_adjectives = list(
            EMOTION_ALL_ADJECTIVES
        )
    else:
        selected_adjectives = list(adjectives)

    unknown = sorted(
        set(selected_adjectives)
        - set(EMOTION_ALL_ADJECTIVES)
    )

    if unknown:
        raise ValueError(
            "Unknown emotion adjectives: "
            f"{unknown}\n"
            f"Allowed adjectives: "
            f"{EMOTION_ALL_ADJECTIVES}"
        )

    selected_calm = [
        a
        for a in EMOTION_CALM_ADJECTIVES
        if a in selected_adjectives
    ]

    selected_angry = [
        a
        for a in EMOTION_ANGRY_ADJECTIVES
        if a in selected_adjectives
    ]

    if len(selected_calm) == 0:
        raise ValueError(
            "At least one calm adjective must be selected."
        )

    if len(selected_angry) == 0:
        raise ValueError(
            "At least one angry adjective must be selected."
        )

    print(
        f"[emotion_adjectives] calm adjectives: "
        f"{selected_calm}"
    )

    print(
        f"[emotion_adjectives] angry adjectives: "
        f"{selected_angry}"
    )

    # -------------------------------------------------------------
    # Collect everything first.
    # -------------------------------------------------------------

    calm_items = _collect_emotion_adjective_items(
        dataset_root,
        negative_domain,
        selected_calm,
    )

    angry_items = _collect_emotion_adjective_items(
        dataset_root,
        positive_domain,
        selected_angry,
    )

    # -------------------------------------------------------------
    # Split by BASE SOUND, not by individual edit.
    # -------------------------------------------------------------

    all_base_keys = sorted(
        {
            item["base_key"]
            for item in calm_items + angry_items
        }
    )

    if len(all_base_keys) == 0:
        raise RuntimeError(
            "No base sound keys found in adjective dataset."
        )

    rng = random.Random(split_seed)
    rng.shuffle(all_base_keys)

    n_val = int(
        round(
            len(all_base_keys)
            * val_fraction
        )
    )

    if (
        val_fraction > 0.0
        and len(all_base_keys) > 1
    ):
        n_val = max(1, n_val)

    n_val = min(
        n_val,
        len(all_base_keys),
    )

    val_keys = set(
        all_base_keys[:n_val]
    )

    train_keys = set(
        all_base_keys[n_val:]
    )

    selected_keys = (
        train_keys
        if split == "train"
        else val_keys
    )

    calm_selected = [
        item
        for item in calm_items
        if item["base_key"]
        in selected_keys
    ]

    angry_selected = [
        item
        for item in angry_items
        if item["base_key"]
        in selected_keys
    ]

    # -------------------------------------------------------------
    # Shuffle before applying a maximum.
    #
    # This is important because otherwise sorted input would make
    # max_items_per_domain heavily favor the first adjective folder.
    # -------------------------------------------------------------

    calm_rng = random.Random(
        split_seed + 1001
    )

    angry_rng = random.Random(
        split_seed + 2001
    )

    calm_rng.shuffle(calm_selected)
    angry_rng.shuffle(angry_selected)

    if max_items_per_domain is not None:
        calm_selected = calm_selected[
            :max_items_per_domain
        ]

        angry_selected = angry_selected[
            :max_items_per_domain
        ]

    print(
        f"[emotion_adjectives/{split}] "
        f"base sounds: {len(selected_keys)}"
    )

    print(
        f"[emotion_adjectives/{split}] "
        f"{negative_domain}: "
        f"{len(calm_selected)} files"
    )

    print(
        f"[emotion_adjectives/{split}] "
        f"{positive_domain}: "
        f"{len(angry_selected)} files"
    )

    return {
        negative_domain: calm_selected,
        positive_domain: angry_selected,
    }


def make_emotion_adjective_directional_samples(
    unpaired_items: Dict[str, List[dict]],
    negative_domain: str = "calm",
    positive_domain: str = "angry",
):
    """
    Slider convention:

        direction +1 : calm  -> angry
        direction -1 : angry -> calm

    These are unpaired samples: target_path=None.
    """

    samples = []

    # Calm -> Angry
    for item in unpaired_items.get(
        negative_domain,
        [],
    ):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": +1,
            "source_domain": negative_domain,
            "target_domain": positive_domain,
            "paired": False,
            "adjective": item["adjective"],
            "base_key": item["base_key"],
        })

    # Angry -> Calm
    for item in unpaired_items.get(
        positive_domain,
        [],
    ):
        samples.append({
            "song": item["song"],
            "segment": item["segment"],
            "source_path": item["path"],
            "target_path": None,
            "direction": -1,
            "source_domain": positive_domain,
            "target_domain": negative_domain,
            "paired": False,
            "adjective": item["adjective"],
            "base_key": item["base_key"],
        })

    return samples