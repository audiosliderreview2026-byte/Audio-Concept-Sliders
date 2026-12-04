# Accompanying preprint

**Etienne Bost. _Audio Concept Sliders: Fine-Grained Semantic Editing from Hybrid Real-Synthetic Examples._ Preprint, 1 December 2026. HAL `hal-05888084`, version 1.**

- [HAL record and full text](https://hal.science/hal-05888084v1)
- [Original supplied record link](https://hal.science/view/index/docid/5888084)
- [Official HAL BibTeX](../CITATION.bib)
- [GitHub citation metadata](../CITATION.cff)
- [Listening demonstrations](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/)

## Paper-to-code guide

| Paper component | Repository entry point |
| --- | --- |
| Hybrid construction of concept examples | [Dataset preparation](../training/dataset_build), [training data](../data/README.md), and the [editing](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/editing.html)/[generation](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/generation.html) browsers |
| Reusable LoRA control and inversion-based editing | [Training and inference](../training/README.md), with [adapter provenance](../checkpoints/README.md) |
| Reference-density plausibility score | [PCA/GMM fitting and scoring](../evaluation/objective/README.md) |
| CLAP emotional alignment and preservation | [Combined objective notebook](../evaluation/objective/objective_metrics.ipynb) and [reverse-edit implementation](../training/audioldm2_slider/reverse_slider_edits.py) |
| Three perceptual experiments | [Study app](../app/README.md), [subjective analyses](../evaluation/subjective/README.md), and [de-identified data](../docs/DATA_HANDLING.md) |
| Intensity/cadence baseline and residual analysis | [Phase-2 notebook](../evaluation/subjective/phase2_emotion.ipynb) and its reviewed acoustic-feature tables |
| Figure code and preserved illustrations | [Standalone thesis figure package](../thesis_figures/README.md), its [42-figure source map](../thesis_figures/SOURCE_MAP.md), and the [existing analysis-driven figure pipeline](../evaluation/figures/README.md) |

## Reading the release alongside the paper

The paper's core construction uses real recordings for acoustic variety and prompt-based edits for the semantic endpoints. A learned low-rank update turns that contrast into a reusable signed control on a new recording. Calm–angry footsteps are the evaluated case study, not evidence that every semantic attribute is already supported.

The repository also contains developmental training variants, earlier evaluation scripts and illustrations from the broader thesis. Their presence does not make them the exact configuration of every paper experiment. Match checkpoint provenance, waveform versions, reference corpora and saved configurations before claiming an exact reproduction. The preprint distinguishes plausibility, semantic control and preservation, and qualifies its source-dependent effects and sparse per-stimulus judgments; curated listening examples should be read in that context.

The thesis package can redraw supplied plotting tables without neural models or a participant database. It separately identifies Python schematics, numerical plots, editable LaTeX, display-only color reconstructions and frozen assets. It is not a new experiment or a guarantee that every paper figure can be regenerated from raw data with one command. See the [integration notes](../thesis_figures/INTEGRATION.md) for what was checked after copying it into this repository.

The paper's CC BY-NC-SA 4.0 notice applies to the paper. It does not silently assign a new license to this repository's code, audio, data or third-party figures; their existing notices remain applicable.
