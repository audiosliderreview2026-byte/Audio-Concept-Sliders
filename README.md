# Audio Concept Sliders

**Fine-grained semantic editing from hybrid real–synthetic examples.**

[Read the preprint](https://hal.science/hal-05888084v1) · [Listen to the demos](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/) · [Train a slider](training/README.md) · [Evaluate](evaluation/README.md) · [Reproduce thesis figures](thesis_figures/README.md)

Audio Concept Sliders turn an example-defined perceptual contrast into a reusable control for an existing recording. Real recordings provide varied acoustic performances; source-conditioned generative edits construct contrasting semantic examples. A low-rank update to a frozen AudioLDM2 denoiser then supplies a signed editing strength, with inversion anchoring inference to a new input.

The evaluated case study is **calm–angry footstep editing**. This repository brings together the hybrid training-data construction, LoRA training and rendering, a reference-density plausibility metric, and three perceptual experiments assessing naturalness, emotion and preservation. Effects depend on the source, and stronger edits can cost naturalness or recognizable source attributes. Listening examples illustrate selected cases; they are not a guarantee of uniform or monotonic behavior.

**Preprint:** Etienne Bost, *Audio Concept Sliders: Fine-Grained Semantic Editing from Hybrid Real-Synthetic Examples* (2026), HAL `hal-05888084`. See the [paper-to-code guide](docs/PAPER.md), [BibTeX](CITATION.bib) or GitHub’s “Cite this repository” action.

## Listen and explore

| What would you like to hear? | Direct links |
| --- | --- |
| The learned slider on one recording | [Slider effect](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/slider.html) |
| How the perceptual experiments work | [Phase 1: naturalness](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase1.html) · [Phase 2: emotion](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase2.html) · [Phase 3: preservation](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/phase3.html) |
| The training-data construction | [Prompt editing](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/editing.html) · [Prompt generation](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/generation.html) |
| All available recording collections | [Complete sound library](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/library.html) |

## From examples to a reusable control

```mermaid
flowchart TB
    subgraph construction["Construct the examples"]
        direction LR
        real["Real recordings"] --> event["Retrieve and isolate the event"]
        event --> poles["Prompt-edit toward two semantic poles"]
        poles --> lora["Learn one LoRA direction"]
    end
    subgraph editing["Edit a new recording"]
        direction LR
        input["Input recording"] --> inversion["DDIM inversion"]
        inversion --> denoise["Denoise with signed strength alpha"]
        denoise --> output["Edited audio"]
    end
    lora --> denoise
    classDef source fill:#e9f4fa,stroke:#36789d,color:#132d40
    classDef control fill:#fff0e2,stroke:#bd6a35,color:#4b2914
    class real,event,input,inversion source
    class poles,lora,denoise,output control
```

The [paper](https://hal.science/hal-05888084v1) explains the construction and learning objective. The code also retains developmental variants and material from the wider thesis; use saved configurations, adapter provenance and waveform-version metadata when reproducing a specific experiment.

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
| [thesis_figures](thesis_figures/README.md) | Standalone code, plotting inputs, schematics, LaTeX and preserved assets for 42 thesis figures |
| [figures](figures) | Existing experimental PDF figure snapshot |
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

## Reproduce thesis figures

The supplied [thesis figure package](thesis_figures/README.md) is self-contained for its default plotting workflow. It includes a [per-figure source map](thesis_figures/SOURCE_MAP.md), numerical plotting inputs, diagram scripts, LaTeX snippets and frozen assets.

```bash
python -m pip install -r thesis_figures/requirements.txt
python thesis_figures/reproduce.py --check
python thesis_figures/reproduce.py --all
```

Outputs go to `thesis_figures/output/`. This redraws available figures and preserves assets with no recovered numerical source; it does not rerun model training or pretend that frozen images were regenerated. Two adjective heatmaps are explicitly display-only color reconstructions. The [integration notes](thesis_figures/INTEGRATION.md) explain validation and optional rebuilding from this repository’s experiment data.

For the earlier analysis-driven experimental figure pipeline, see [evaluation/figures](evaluation/figures/README.md). Thesis and preprint layouts are related snapshots, rather than a claim of pixel-identical outputs from one universal plotting command.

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

## Citation

Please cite the [accompanying preprint](https://hal.science/hal-05888084v1) when using this work. [CITATION.bib](CITATION.bib) contains HAL’s official BibTeX, and [CITATION.cff](CITATION.cff) supplies GitHub’s citation metadata. The [paper-to-code guide](docs/PAPER.md) links the method, evaluation and figure sources.
