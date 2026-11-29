# Perceptual listening-study app

The current study implementation includes all three phases, calibration, fixed practice examples, timed breaks, spoken-digit attention checks, one final repeated trial, resume support and incremental response/event saving. Trial orders for participant slots 1–512 are in `trial_orders_output/`. The audio archive restores the exact `static/stimulis/…` URLs used by the JSON orders.

## Run locally

From the repository root:

```bash
python -m pip install -r app/requirements.txt
python scripts/fetch_assets.py --group app_audio
python scripts/run_app.py --port 5000
```

Example URLs:

- `http://127.0.0.1:5000/phase1?prolificID=local-test-001`
- `http://127.0.0.1:5000/phase2?prolificID=local-test-001`
- `http://127.0.0.1:5000/phase3?prolificID=local-test-001`

The same dummy ID can be used across phases. Each phase has its own slot allocation. `STUDY_ID` and `SESSION_ID` are optional Prolific URL parameters. Page reload resumes the same participant; use another dummy ID for a fresh session. Existing preview IDs and their special routes are documented by the current `common.js` and Flask handlers; ordinary dummy IDs run the full flow.

A fresh SQLite database is initialized automatically on import. `STUDY_DATABASE=/absolute/path/to/new.sqlite` can override its location. Never point this at `data/subjective/results_anonymized.sqlite`: that is an analysis-only export, not a live database.

## Saving and operations

Responses are saved incrementally. From `app/`:

```bash
python study_status.py --help
python export_results.py --help
python set_assignment_validity.py --help
```

See [RESULTS.md](RESULTS.md) for snapshots and assignment controls. Use the backup/export utility rather than copying a live SQLite database during writes. Feedback collected in a new local/production session remains private in that live database; shared snapshot exports remove it.

## Audio and calibration

See [RMS_LEVELS.md](RMS_LEVELS.md) and [TURCHET_LEVELS.md](TURCHET_LEVELS.md). Do not apply independent peak normalization to the provided WAVs. Calibration, matched edits, originals and Turchet playback versions are part of the stimulus definition. Trial construction is in `evaluation/subjective/trial_construction.ipynb` and requires the full ten-second source archive.

The bundled private attention files make a local installation self-contained. Their mapping is public in this research repository, so regenerate fresh opaque filenames and a private mapping before a new live recruitment; publishing checks is not bot-proofing. Do not serve `private_assets/` as static files.

## Hosting

This organized repository uses `app/` as the Flask project directory. For PythonAnywhere, point the WSGI import path to `/home/USERNAME/Audio-Concept-Sliders/app`, activate an environment containing `app/requirements.txt`, import `from flask_app import app as application`, and map `/static/` to that app's `static/` folder. Keep the SQLite database on a writable persistent filesystem with adequate free space. The development server above is for local checks.

Completion links currently belong to the original study. Update them in `static/js/common.js` and review assignment overrides before recruiting for another study. The previously deployed `Perceptive-experiements` repository is independent of this consolidated repository.
