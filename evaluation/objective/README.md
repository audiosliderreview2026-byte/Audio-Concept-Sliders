# Objective evaluation

**Start with [the end-to-end workflow](WORKFLOW.md)** for setup and commands, or **[objective_metrics.ipynb](objective_metrics.ipynb)** for the combined objective results and figures (original Mac filename: `XP123_objective_metrics.ipynb`).

| Task | Main implementation |
| --- | --- |
| Train the plausibility model | [`fit_gmm_clap_pca_score.py`](fit_gmm_clap_pca_score.py): CLAP embeddings, PCA, GMM fitting, cached features, saved models and per-file scores |
| Score the structured study dataset | [`score_structured_gmm_dataset.py`](score_structured_gmm_dataset.py), including family/reference mappings |
| Score legacy edit folders | [`eval_existing_edits_gmm_likelihood.py`](eval_existing_edits_gmm_likelihood.py) |
| Render the study-style alpha edits | [`../../training/audioldm2_slider/generate_slider_evaluation_updated.py`](../../training/audioldm2_slider/generate_slider_evaluation_updated.py) |
| Render edits and prompt-only baselines | [`inference/batch_render_lora_slider_student_t.py`](inference/batch_render_lora_slider_student_t.py) |
| CLAP emotion metrics and plots | XP2 cells in [`objective_metrics.ipynb`](objective_metrics.ipynb); [`eval_lora_slider_clap.py`](eval_lora_slider_clap.py) retains an earlier joint render/score experiment |
| Study forward/reverse CLAP preservation | [`../../training/audioldm2_slider/reverse_slider_edits.py`](../../training/audioldm2_slider/reverse_slider_edits.py), with plots and coverage checks in the combined notebook |
| Inversion-only identity control | [`eval_inversion_identity_baseline.py`](eval_inversion_identity_baseline.py) |
| Historical perturbation-removal spectral loop | [`eval_slider_identity_loop_optimized.py`](eval_slider_identity_loop_optimized.py), plus the earlier nonoptimized variant |
| Additional plots | [`clap_reference_barplot.py`](clap_reference_barplot.py), [`compute_clap_pca_variance.py`](compute_clap_pca_variance.py), [`plot_xp3_identity_loop.py`](plot_xp3_identity_loop.py) |

## Combined notebook and exports

The main notebook covers:

1. **XP1:** plausibility through normalized CLAP embeddings, PCA and GMM log likelihood.
2. **XP2:** calm/angry audio–text alignment, with and without “footsteps”, and changes from matched originals.
3. **XP3:** original–forward and original–reverse CLAP similarity, with explicit provisional coverage.
4. A combined metric table for correlations with the perceptual results.

`study_experiment_results/` contains the metric exports used by the notebook. `xp2_study_clap/` contains CLAP score exports and source/alpha summaries. These allow inspection of existing results without rerendering audio. Exact metrics still require their matching source files and model/preprocessing configuration.

`archive/xp2.ipynb` is the earlier `XP2.ipynb`; `archive/xp3_figure.ipynb` is the earlier `XP3 Figure.ipynb`. Supporting NTI variants remain in `nti_supporting_scripts/`. Their historical settings and metric definitions should not silently replace those of the main study.

The current thesis PDF pipeline is documented in [`../figures/README.md`](../figures/README.md). The saved PDF snapshot is at [`../../figures`](../../figures).

## Source audit and execution

[`source_inventory.json`](source_inventory.json) maps every non-checkpoint Python source and the three original objective notebooks from the local evaluation folder to this repository. Python implementations match the source, apart from an already corrected trailing syntax typo in the GMM fitter. Notebook setup/paths are portable, links follow the renamed files, and outputs are cleared.

From the repository root:

```bash
python scripts/run_evaluation.py --list
python scripts/run_evaluation.py fit-gmm --help
python scripts/run_evaluation.py render-edits --help
python scripts/run_evaluation.py reverse-edits --help
```

Use the separate objective environment for scoring and the training environment for AudioLDM2 rendering; see [WORKFLOW.md](WORKFLOW.md). Backbone models, reference training audio and historical fitted GMM/PCA binaries are not embedded in this folder. Packaging and CLI checks are not a new end-to-end GPU/model-fitting run.

Ten-second edit metrics and five-second listening excerpts have different temporal support. Turchet scores must match the exact playback version. Missing reverse renders remain missing rather than being silently replaced with forward scores.
