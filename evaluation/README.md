# Evaluation: metrics, listening studies and figures

This folder contains the evaluation code from the original Mac project, organized alongside the perceptual studies. Start with **[objective evaluation](objective/README.md)** for GMM, CLAP, example rendering and identity preservation, or open **[the combined XP1–XP3 notebook](objective/objective_metrics.ipynb)** for objective-results figures.

| Part | Code and notebooks |
| --- | --- |
| Fit the plausibility model | [`objective/fit_gmm_clap_pca_score.py`](objective/fit_gmm_clap_pca_score.py): normalized CLAP embeddings → PCA → GMM, including fitted-model and score exports |
| Score the study audio | [`objective/score_structured_gmm_dataset.py`](objective/score_structured_gmm_dataset.py), with `levels.json`/reference matching; legacy folder scoring is retained separately |
| Render evaluation edits | [`../training/audioldm2_slider/generate_slider_evaluation_updated.py`](../training/audioldm2_slider/generate_slider_evaluation_updated.py) and [`objective/inference/batch_render_lora_slider_student_t.py`](objective/inference/batch_render_lora_slider_student_t.py) |
| CLAP emotional alignment | [Combined objective notebook](objective/objective_metrics.ipynb): both adjective-only and adjective-plus-footsteps queries, matched-original changes and Turchet scoring; [historical combined renderer/scorer](objective/eval_lora_slider_clap.py) |
| Forward/reverse identity metrics | [`../training/audioldm2_slider/reverse_slider_edits.py`](../training/audioldm2_slider/reverse_slider_edits.py): plan, render and CLAP-score matched originals, forward edits and reverse edits; results plotted in the combined notebook |
| Additional identity controls | [Inversion-only baseline](objective/eval_inversion_identity_baseline.py) and [perturbation-removal spectral loop](objective/eval_slider_identity_loop_optimized.py), distinct from the main study's CLAP metric |
| Perceptual evaluation | [Three phase-analysis notebooks and trial construction](subjective/README.md) |
| Thesis-wide figures | [Standalone package, 42-figure inventory and reproduction launcher](../thesis_figures/README.md) |
| Publication figures | [Figure pipeline](figures/README.md), plus saved PDFs in [`../figures`](../figures) |
| Generation versus editing | [Prompt-comparison code, tables and notebooks](prompt_comparison/README.md) |

## Run entry points

From the repository root:

```bash
python scripts/run_evaluation.py --list
python scripts/run_evaluation.py fit-gmm --help
python scripts/run_evaluation.py render-edits --help
python scripts/run_evaluation.py reverse-edits --help
```

The launcher adds the training/model package and vendored AudioLDM2 paths, then forwards arguments unchanged. It does not choose checkpoints, change scientific parameters, download models or start GPU work on its own. Use `--dry-run` before the tool name to inspect a command.

See the [end-to-end objective workflow](objective/WORKFLOW.md) for environments, actual argument names and fit/render/score/plot examples. The objective source inventory records the correspondence to the original local filenames. Large audio/model files remain in downloadable releases; outputs and caches are ignored rather than committed to ordinary Git history.
