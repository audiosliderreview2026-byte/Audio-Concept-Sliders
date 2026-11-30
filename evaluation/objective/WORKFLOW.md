# Objective evaluation: render, fit, score and plot

Run commands from the **repository root**. The Python scripts and notebooks are the original evaluation implementations, with portable repository paths and cleared notebook outputs. They preserve the distinctions between study metrics, older exploratory metrics and rendering variants.

## 1. Environments and inputs

For CLAP feature extraction, PCA/GMM fitting and the combined objective-results notebook:

```bash
conda env create -f environment-objective.yml
conda activate audio-concept-sliders-objective
python scripts/fetch_assets.py --group app_audio study_audio_10s
```

The objective recipe adds matched PyTorch/Torchaudio/Torchvision versions and Transformers to the analysis dependencies. GPU/CUDA wheel selection is machine-specific. It is an environment recipe, not an exact historical lockfile. Only rendering needs the separate legacy AudioLDM2 environment in `environment.yml`; do not install both incompatible NumPy/Librosa sets into one environment.

Supply the CLAP checkpoint `laion/clap-htsat-unfused` or a local copy. The reference corpus used for GMM training must also be supplied separately; the repository does not bundle AudioCaps or the historical cluster's fitted PCA/GMM pickles. Do not fit the reference distribution on the edited test set. Use lossless WAV/FLAC source files, not website Opus previews.

## 2. Render alpha-edited examples

In the training environment, choose your backbone, adapter and **matching rank**. The filenames in the checkpoint catalog do not establish which adapter produced a particular study export.

```bash
conda activate audio-concept-sliders
python scripts/fetch_assets.py --group checkpoints
python scripts/run_evaluation.py render-edits \
  --model_path /path/to/audioldm2 \
  --lora_checkpoint /path/to/adapter.pt \
  --lora_rank 16 \
  --input_dir /path/to/original_wavs \
  --output_dir outputs/evaluation_edits \
  --num_edits_per_sound 30 \
  --student_df 3 --student_scale 5 --student_center 0 \
  --steps 200 --cfg_scale 1 --audio_length_s 10 --seed 46
```

These are explicit example settings, not a claim that one command reproduces every historical cohort. `generate_slider_evaluation_updated.py` uses deterministic per-source Student-t alpha sampling and DDIM inversion, with output metadata and sharding options. Match the desired experiment's recorded settings, checkpoint sign conventions and level treatment. App RMS matching and five-second splitting are separate preparation steps; rendering alone does not recreate them.

For the earlier renderer that also creates positive/negative prompt-only baselines, inspect:

```bash
python scripts/run_evaluation.py render-baselines --help
```

Its required options are `--input_folder`, `--output_folder`, `--prompt_target`, `--prompt_positive`, `--prompt_negative`, `--model_path` and `--lora_checkpoint`. It is a distinct variant, not an alias for the study renderer.

## 3. Train PCA + GMM and score audio

Activate the objective environment. Fit the density model on an independent reference collection, then score the chosen evaluation audio:

```bash
conda activate audio-concept-sliders-objective
python scripts/run_evaluation.py fit-gmm \
  --reference_audio_dir /path/to/reference_audio \
  --score_audio_dir /path/to/edited_wavs \
  --clap_model_path laion/clap-htsat-unfused \
  --output_dir outputs/gmm_reference \
  --pca_dim 183 --n_components 32 --covariance_type full \
  --reg_covar 1e-5 --max_iter 300 --random_state 0 \
  --batch_size 16 --device cpu
```

The exported study configuration identifies PCA dimension 183, 32 components, full covariance and regularization `1e-5`; it does not provide complete training-corpus provenance. Those settings alone do not guarantee identical refitted scores. The reference set must contain enough valid recordings for the requested PCA and GMM. Add `--local_files_only` when using a fully downloaded local CLAP cache. GPU scoring uses `--device cuda` where supported.

The fitter exports cached normalized CLAP embeddings/file lists, PCA and GMM pickles, model metadata, per-file log likelihood and a score summary. The model tag for the example is `clap_pca_gmm_pca183_gmm32_full_reg1e-05`. Its raw log likelihood is not a calibrated probability of perceived naturalness.

Score a structured study tree with the fitted model:

```bash
python scripts/run_evaluation.py score-gmm \
  --dataset_root app/static/stimulis/rms_matched_10s_edits_v1 \
  --originals_root app/static/stimulis \
  --pca_path outputs/gmm_reference/models/clap_pca_gmm_pca183_gmm32_full_reg1e-05_pca.pkl \
  --gmm_path outputs/gmm_reference/models/clap_pca_gmm_pca183_gmm32_full_reg1e-05_gmm.pkl \
  --clap_model_path laion/clap-htsat-unfused \
  --output_dir outputs/objective/xp1_plausibility
```

The scorer reads reference mappings from `levels.json` where present and retains study-family metadata. For older non-study edit folders, use `score-existing-gmm --help`. Use matching CLAP preprocessing/model versions when fitting and scoring; original pickles may require their original scikit-learn version.

## 4. Emotional alignment with CLAP

Open [`objective_metrics.ipynb`](objective_metrics.ipynb), renamed from `XP123_objective_metrics.ipynb`. Its XP2 cells contain the current 20 adjective queries, queries with “footsteps”, the generic footstep query, audio/text embedding extraction, cache validation, original/edit pairing and figure/table exports. Set paths and flags in the first configuration cell. In particular:

- `XP2_STIMULI`: study stimulus root; defaults to `app/static/stimulis`.
- `XP2_CLAP_MODEL`: CLAP model ID or local directory.
- `XP2_CLAP_LOCAL_FILES_ONLY`: defaults to `1`; set to `0` to permit uncached model files.
- `XP2_CLAP_DEVICE`, `XP2_CLAP_BATCH_SIZE`: scoring device and batch size.
- `XP2_CLAP_OUTPUT`: output/cache directory.
- `STUDY_EXPERIMENT_RESULTS`: the objective results folder used by the notebook.

The notebook defaults to offline Hugging Face access. Download/cache the backbone before running, or explicitly launch Jupyter with `HF_HUB_OFFLINE=0`. Computing missing scores requires the exact audio files; provided CSVs permit inspection without rerendering edits. File timestamps/sizes enter the score-cache key, so moving/restoring audio can require cache recomputation.

The older `clap-render-and-score` launcher entry preserves `eval_lora_slider_clap.py`, which jointly renders and scores its own historical prompt lists. Those adjective lists differ from the combined study notebook; do not silently substitute one for the other.

## 5. Forward/reverse identity preservation

The study's reverse pass is implemented in [`../../training/audioldm2_slider/reverse_slider_edits.py`](../../training/audioldm2_slider/reverse_slider_edits.py). First inspect original matching without loading a model:

```bash
python scripts/run_evaluation.py reverse-edits plan \
  --edits app/static/stimulis/rms_matched_10s_edits_v1 \
  --stimuli-root app/static/stimulis
```

Use `--original-dir` when a dataset has no reference mapping. Then render in the training environment, with the appropriate negative/positive adapters or experiment-root metadata:

```bash
conda activate audio-concept-sliders
python scripts/run_evaluation.py reverse-edits render \
  --edits app/static/stimulis/rms_matched_10s_edits_v1 \
  --stimuli-root app/static/stimulis \
  --output outputs/objective/reverse_pass \
  --model-path /path/to/audioldm2 \
  --negative-checkpoint /path/to/negative_adapter.pt \
  --positive-checkpoint /path/to/positive_adapter.pt \
  --rank 16 --steps 200 --seconds 10 --cfg-scale 1
```

Score available original/forward/reverse waveforms in the objective environment:

```bash
conda activate audio-concept-sliders-objective
python scripts/run_evaluation.py reverse-edits score \
  --edits app/static/stimulis/rms_matched_10s_edits_v1 \
  --stimuli-root app/static/stimulis \
  --output outputs/objective/reverse_pass \
  --clap-model laion/clap-htsat-unfused --device cpu
```

The CSV includes original–forward, original–reverse and forward–reverse CLAP cosines, plus recovery (original–reverse minus original–forward). A negative recovery means the reverse result is farther from the original in that representation; it is not directly a walker-identity judgment. The existing study export is explicitly provisional where reverse renders are missing.

For additional historical controls, `identity-reconstruction` runs inversion-only reconstruction. `identity-perturbation` runs the perturbation-removal/reverse loop with **log-mel/STFT cosine**, not the main study's CLAP metric. Its `--project_root` should point to `training/`. Keep these variants separate in analysis.

## 6. Notebooks and final figures

```bash
conda activate audio-concept-sliders-objective
jupyter lab evaluation/objective/objective_metrics.ipynb
```

The combined notebook covers XP1 plausibility, XP2 semantic alignment and XP3 preservation, and exports their joined table for subjective/objective correlations. Original filenames are mapped in `source_inventory.json`. The older XP2 and XP3 figure notebooks are retained under `archive/` for reference; they are not the preferred current analysis entry points.

For the later thesis figure layouts, using already exported objective tables and the anonymized perceptual snapshot:

```bash
conda activate audio-concept-sliders-analysis
python scripts/prepare_data.py
python scripts/run_evaluation.py figures
```

See [`../figures/README.md`](../figures/README.md). Outputs go to `evaluation/figures/output/fig/`; current saved PDFs remain in root `figures/`. A full figure rebuild also needs the study audio used for reviewed acoustic features. Ten-second objective metrics shared by two five-second listening clips and exact-playback Turchet metrics have different temporal support. Preserve these distinctions when joining results.

## Verification limits

The repository packaging audit compares every non-checkpoint Python source and the three original objective notebooks with the local source folder. The GMM fitter's already corrected trailing `main()s` typo remains corrected. Notebook changes are portable setup/path adaptation, valid relative links, output clearing and an explicit CLAP local-cache flag whose offline default preserves the original behavior. Launcher/path checks do not constitute a new GPU rendering, backbone extraction or GMM-training run, and no new perceptual results are produced by this packaging task.
