# Audio Concept Sliders

**[Listen and browse all recordings](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/)** — 16 featured recordings for each listening-study phase, all their available alpha settings within −10 to +10, and the complete sound library of edits, originals, training inputs and the rebuilt Turchet grid.

Dedicated listening links: [slider effect](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/slider.html) · [phase 1](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase1.html) · [phase 2](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase2.html) · [phase 3](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase3.html) · [prompt editing](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/editing.html) · [prompt generation](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/generation.html) · [complete library](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/library.html).

Training, evaluation and listening-study code for continuous semantic audio editing with AudioLDM2 LoRA concept sliders. The main application is calm–angry footstep editing.

## Navigate the project

| Folder | Contents |
|---|---|
| [checkpoints](checkpoints/README.md) | Released adapter catalog, checksums, usage and model-card templates |
| [training](training/README.md) | Slider model, paired/unpaired training, inference, dataset preparation and cluster launch examples |
| [evaluation](evaluation/README.md) | Evaluation index: GMM training, CLAP, rendering, identity metrics and result notebooks |
| [evaluation/subjective](evaluation/subjective/README.md) | Three listening-study notebooks, trial construction and reviewed intensity/cadence measurements |
| [evaluation/objective](evaluation/objective/README.md) | GMM plausibility, CLAP emotion/preservation, objective tables and the combined objective notebook |
| [evaluation/figures](evaluation/figures/README.md) | Scripts that build the research figures |
| [evaluation/prompt_comparison](evaluation/prompt_comparison/README.md) | Prompt-generated versus prompt-edited audio comparisons |
| [figures](figures) | Current PDF figure snapshot |
| [app](app/README.md) | Flask listening-study app, all three phases, calibration, practice, checks and database utilities |
| [data](data/README.md) | De-identified response snapshot and downloadable audio manifests |
| [demo](demo/README.md) | Interactive listening website, curated examples, selection notes and exact playback audio |
| [docs](docs) | Data handling, reproducibility notes and original-to-new file map |

Start with **[local listening-app setup](app/README.md)** or **[analysis setup](evaluation/subjective/README.md)**. Each experiment has a dedicated environment; GPU libraries are unnecessary for running the listening app.

## Quick start: listening app

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders.git
cd Audio-Concept-Sliders
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python scripts/fetch_assets.py --group app_audio
python scripts/run_app.py
```

Open [phase 1](http://127.0.0.1:5000/phase1?prolificID=local-demo-phase1), [phase 2](http://127.0.0.1:5000/phase2?prolificID=local-demo-phase2), or [phase 3](http://127.0.0.1:5000/phase3?prolificID=local-demo-phase3). `USER_ID` is allocated by the database independently for each phase; it need not be supplied in the URL. Local responses go into a **new** `app/db.sqlite`, separate from the shared research snapshot.

## Quick start: analysis

```bash
python -m pip install -r requirements-analysis.txt
python scripts/prepare_data.py
jupyter lab
```

Open the three clearly named notebooks in `evaluation/subjective/`. Basic ratings and timing analysis uses the included de-identified database and objective tables. Listening to clips and remeasuring acoustics requires `python scripts/fetch_assets.py --group app_audio study_audio_10s`. Notebook outputs are intentionally cleared to avoid publishing stale results or identifiers.

## Objective evaluation

The complete local evaluation source is under [evaluation/objective](evaluation/objective/README.md), including GMM training/scoring, CLAP metrics, identity controls and the renamed `XP123_objective_metrics.ipynb` result notebook. See the [render → fit → score → figures workflow](evaluation/objective/WORKFLOW.md).

```bash
python scripts/run_evaluation.py --list
# CLAP/PCA/GMM scoring environment; rendering uses the training environment above.
conda env create -f environment-objective.yml
conda activate audio-concept-sliders-objective
jupyter lab evaluation/objective/objective_metrics.ipynb
```

## Data downloads

Audio, comparison caches and LoRA adapters live in the [research snapshot release](https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders/releases/tag/research-snapshot-2026-11-29), keeping ordinary Git clones small. Every archive has a SHA-256 checksum in [data/assets.json](data/assets.json).

```bash
python scripts/fetch_assets.py --list
python scripts/fetch_assets.py --group training_audio
# Optional: python scripts/fetch_assets.py --all
```

See [data provenance and privacy](docs/DATA_HANDLING.md), [reproducibility limits](docs/REPRODUCIBILITY.md), and [third-party notices](THIRD_PARTY_NOTICES.md). The research snapshot retains actual playback-version distinctions; old and rebuilt Turchet grids must not be silently pooled as identical stimuli.

## Conda environments

Run these commands from the repository root:

```bash
# Model training / rendering (legacy AudioLDM frontend)
conda env create -f environment.yml
conda activate audio-concept-sliders

# Analysis notebooks and the Flask listening app, in a separate environment
conda env create -f environment-analysis.yml
conda activate audio-concept-sliders-analysis
```

The recipes deliberately separate incompatible frontend and analysis dependency constraints. They are installation recipes, not exact historical lockfiles. See [training setup](training/README.md) and [checkpoints](checkpoints/README.md) for model compatibility and unverified provenance.
