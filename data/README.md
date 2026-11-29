# Research data

`subjective/results_anonymized.sqlite.gz` is the de-identified analysis snapshot. Run `python scripts/prepare_data.py` to unpack it. A data dictionary and privacy transformations are in [../docs/DATA_HANDLING.md](../docs/DATA_HANDLING.md).

Large assets are stored in the research snapshot release and restored with `scripts/fetch_assets.py`. Use `--list` for exact counts and compressed sizes. `assets.json` records every archive checksum and file count.

| Group | Restored contents |
|---|---|
| `app_audio` | All supplied five-second clips, legacy/rebuilt Turchet versions, RMS-matched playback files, calibration and fixed practice sounds |
| `study_audio_10s` | Unsplit study originals/edits, residuals, restored mixtures and separate RMS-matched ten-second edits |
| `training_audio` | Adjective-edited calm/angry training examples and neutral recordings |
| `generated_prompt_audio` | Prompt-generated comparison recordings, including neutral |
| `checkpoints` | Historical LoRA adapters; obtain the backbone separately |
| `comparison_cache` | Saved CLAP/spectral/rhythm feature caches for exploratory comparisons |

Original and processed versions are retained intentionally. Do not mix them or independently normalize playback audio. Audio provenance and source permissions remain those of the underlying recordings; inclusion does not grant a blanket license for third-party source audio.
