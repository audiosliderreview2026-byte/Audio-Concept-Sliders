# Objective evaluation

Start with [objective_metrics.ipynb](objective_metrics.ipynb), renamed from `XP123_objective_metrics.ipynb`:

1. **XP1:** plausibility through CLAP/PCA GMM log likelihood.
2. **XP2:** audio/text CLAP alignment with calm/angry adjectives, with and without “footsteps”, and changes relative to matched originals.
3. **XP3:** original–forward and original–reverse CLAP similarity.

`study_experiment_results/` contains exported metric tables, including the table used for pointwise objective–subjective correlations. These exports are included so plotting need not repeat GPU scoring. `archive/` contains earlier objective notebooks. Python scoring, reverse-rendering, GMM fitting and supporting NTI scripts are retained alongside the notebook.

Install `requirements-analysis.txt` to inspect tables; scoring additionally needs `requirements-training.txt`, separately downloaded model weights and the requested audio archives. The CLAP backbone can be obtained from Hugging Face (`laion/clap-htsat-unfused`). The original notebook uses an offline model cache by default; download weights first or change that explicit setting before recomputing.

Ten-second edit metrics and five-second listening excerpts differ in temporal support. Turchet scores must match the exact playback version. Reverse renders in this snapshot may be incomplete; do not treat missing rows as a random sample or silently replace them with forward scores.

The source scripts retain research/cluster argument options. Inspect `python SCRIPT --help` and set model/data/output paths before launching expensive recomputations.
