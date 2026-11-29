# Subjective evaluation

| Notebook | Purpose |
|---|---|
| [phase1_plausibility.ipynb](phase1_plausibility.ipynb) | Naturalness, artefacts, audibility, attention/repeat checks, timings and objective correspondence |
| [phase2_emotion.ipynb](phase2_emotion.ipynb) | Emotion ratings and edit-minus-original shifts, exact Turchet heatmaps, PK/cadence review, grid model and alpha residuals |
| [phase3_preservation.ipynb](phase3_preservation.ipynb) | Ground, walker and background preservation, questionnaire gates, timings and objective correspondence |
| [trial_construction.ipynb](trial_construction.ipynb) | Rebuild 512 participant-slot orders and five-second stimuli from ten-second sources |
| `archive/` | Earlier analysis, progress-review and trial-building notebooks; retained for provenance, not the recommended starting point |

From the repository root, install `requirements-analysis.txt`, run `python scripts/prepare_data.py`, then `jupyter lab`. The first code cell locates the checkout, configures imports and uses `app/` as the working directory so saved static audio URLs remain valid. This does not open or modify a production database.

The shared SQLite export uses stable anonymous participant aliases. `participants.is_internal_test` preserves pilot/test exclusions without retaining their names. The `prolific_id` column name is retained for compatibility, but its values are pseudonyms. All feedback records and text are absent. Dates are synthetic, shifted independently for each participant, so only within-participant elapsed durations remain interpretable.

`features/` holds feature caches and the reviewed event-detection decisions. Failed clips and clips with fewer than two detected steps are excluded only from the acoustic-model analysis. The saved closest-peaks overrides remain explicit. Main perceptual analyses do not automatically discard a participant for a failed attention check.

Download `app_audio` for five-second listening and `study_audio_10s` for source audio, reconstruction and trial construction. The objective correspondence sections read `evaluation/objective/study_experiment_results/tables/study_metrics_for_perceptual_correlations.csv`. That metric snapshot can have less coverage than the current responses; missing matches remain missing.

Archive notebooks preserve old exploratory assumptions and may require selecting current anonymous aliases or updating historical cluster paths. Use the three primary notebooks for the supported analysis flow.
