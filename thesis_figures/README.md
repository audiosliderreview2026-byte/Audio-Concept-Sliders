# Thesis figure sources

This standalone figure package is included in [Audio Concept Sliders](../README.md), alongside the [accompanying preprint](https://hal.science/hal-05888084v1). See [INTEGRATION.md](INTEGRATION.md) for commands from this repository root and the import validation. The package can also be used independently in a thesis documentation repository.
It inventories **all 42 figure environments** in the submitted local thesis
source. It distinguishes regenerating a plot from numerical inputs, drawing
a schematic, compiling an existing LaTeX diagram, and preserving an image.

## Quick start

Use Python 3.11 or 3.12 in a virtual environment:

```bash
cd thesis_figures
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell, instead:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py --list
python reproduce.py --check
python reproduce.py --all
```

`--all` regenerates the available Python figures, copies the remaining images
from the preserved snapshot, and places the original LaTeX diagram snippets
in `output/latex/`. It does **not** claim to regenerate the missing-source
images or to compile LaTeX. No audio download, GPU, pretrained model, or
private participant database is needed for this default workflow.

The output uses the filenames in the thesis `\includegraphics` commands.
To regenerate individual groups or choose another output directory:

```bash
python reproduce.py --group schematics
python reproduce.py --group heatmaps
python reproduce.py --group results --output /path/to/figure-output
python reproduce.py --group assets latex
```

Omitting all flags draws the schematics and adjective heatmaps only. Sources
and supplied data are read-only; generated files go under `output/` by default.
`reproduction_report.json` records which commands ran. The launcher stops with
a nonzero exit status if a requested drawing step fails.

## What is reproducible?

| Figures | Material supplied | Scope |
|---|---|---|
| Seven Python schematics/density plots | `schematics/` | Diffusion, sampling trajectories, text conditioning, inversion, continuous concept, data-construction pipelines, and analytical Student-t sampling density. Random illustrative textures use fixed seeds; these are not experimental denoiser outputs. |
| Fourteen Chapter 5 results figures | `analysis/` and `data/plot_inputs.json.gz` | Replots measured objective scores, de-identified human ratings, acoustic features, grid predictions/residuals, and objective–subjective correlations. Includes additional sensitivity displays. |
| Two adjective heatmaps | `plot_heatmaps.py` and `data/*_colours.json` | **Display reproduction only.** Reconstructs the exact RGB cell colours and colourbar fills extracted from the final vector PDFs. The original numerical CLAP matrices were not found. No numerical similarity values are inferred from colours; these JSON files are not suitable for statistical reanalysis. |
| Three LaTeX diagrams | `latex/` | Original editable source extracted from the thesis; compile in the thesis, which supplies the labels, citations, TikZ libraries and styles. |
| Sixteen remaining figures | `assets/frozen/` | Exact submitted assets, including screenshots, raster diagrams and Chapter 6 plots whose editable source or underlying numerical data was not found. Copying these preserves the thesis but is **not regeneration**. |

`manifest.json` identifies every figure, its chapter and label, drawing source,
status, and the SHA-256 hash of its submitted asset. The manifest is the
authoritative per-figure inventory.

The plotting archive is a small JSON/gzip dataset, not an executable pickle.
It contains only the columns needed to draw the results: objective metric
exports, pseudonymous participant labels, ratings, stimulus/source identifiers,
cached acoustic measurements, and model predictions. It excludes free-text
feedback, response payloads, participant contact information and timestamps.
The main-trial counts are 2,574 / 7,600 / 1,800 for plausibility, emotional
expression, and preservation. Input provenance is recorded in
`data/plot_inputs_provenance.json`.

## Recomputing results from the experiment repository

The default results command redraws the supplied plotting tables; it does not
run neural scoring, extract fresh audio features, or refit the acoustic model.
To rebuild those plotting inputs and summaries from the released experiment
snapshot, use a checkout of the companion repository:

<https://github.com/audiosliderreview2026-byte/Audio-Concept-Sliders>

```bash
python reproduce.py --group results --experiment-repo /path/to/Audio-Concept-Sliders
```

This optional path requires the companion repository's three subjective
notebooks, objective metric CSV exports, reviewed acoustic-feature tables,
measured PK cache and de-identified SQLite response snapshot (compressed or
uncompressed). Its notebook setup may decompress that snapshot within the
experiment checkout. Intermediate analysis objects stay in the selected
output directory's `results/.work/`, not in this package's distributed data.
The pipeline executes selected analysis cells from those notebooks, so use
a trusted checkout. Changes to notebook structure can require updating the
selected cell indices in `analysis/collect_evidence.py`.

By default this path uses saved PK measurements and event detections, avoiding
the need to ship the entire WAV collection. It recovers the predetermined
grid-level offset from saved synthesis-target metadata, **not** by fitting
measured values to filenames. It skips notebook audition widgets only.
To validate/recompute acoustic features from the original playback waveforms:

```bash
python reproduce.py --group results --experiment-repo /path/to/Audio-Concept-Sliders --remeasure-audio
```

That option also needs the audio assets and synthesis manifest described in
the companion repository. Neural scoring, model training and representation
extraction belong to the companion experiment code and are not part of this
plotting package.

## Scientific and visual fidelity

The empirical scripts preserve the participant/source balancing, quantile
binning, fixed bootstrap seeds, inclusion windows, playback-version selection,
and pooled descriptive correlation calculations of the recovered plotting
pipeline. They do not add significance claims or convert single-trial ratings
into multi-listener stimulus means. The display windows do not introduce new
exclusions beyond those in the analysis code.

The exact final PDFs are supplied in `assets/frozen/`. A numerical redraw can
differ visually from them: later manual font/layout changes, font availability,
library versions, or updates to an external response snapshot can affect the
result. In particular, the regenerated acoustic-validation figure follows the
underlying plotting code; its preserved PDF contains the later enlarged-label
layout. Use the preserved files when exact submission appearance is required.
Recomputed held-out model predictions and bootstrap estimates can also vary
with the numerical environment; check them before replacing a thesis figure.

## Assets and attribution

The Ableton screenshot and AudioLDM 2 architecture figure are third-party
material. Preserve the thesis attribution and verify redistribution terms
before publishing those assets under your repository's own licence. This
package grants no additional licence for them. The food example is an
AI-generated illustration, not a cooking-control experiment or a deterministic
Python drawing. The four Chapter 6 figures require their original plotting
data/code for numerical regeneration; PRISM's unpublished recordings are not
included or made public by this package.

No blanket licence is added here: apply the thesis repository's licence to the
original code after checking the existing experiment-code licence, and retain
separate notices for third-party material.
