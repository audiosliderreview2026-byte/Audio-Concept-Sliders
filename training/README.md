# Slider training and inference

`audioldm2_slider/` is the importable model package. It contains LoRA injection, inversion/diffusion helpers, audio frontend, trainer, dataset loaders and rendering entry points. `dataset_build/` contains data preparation; `notebooks/` contains cleaned training/listening/evaluation notebooks. `archive/previous_public_release/` preserves the earlier public implementation. Cluster scripts are examples and require your own scheduler, environment and model paths.

## Environment

Create the dedicated training environment from the repository root (a CUDA GPU is recommended for full runs):

```bash
conda env create -f environment.yml
conda activate audio-concept-sliders
```

The recipe is based on the earlier public environment. The legacy `audioldm==0.1.1` frontend requires NumPy ≤1.23.5 and Librosa 0.9.2, so it is intentionally separate from the newer analysis environment. PyTorch, Torchaudio and Torchvision versions are matched in `requirements-training.txt`. GPU drivers and platform-specific CUDA wheel selection remain machine-specific. With this environment active:

```bash
export PYTHONPATH="$PWD/training${PYTHONPATH:+:$PYTHONPATH}"
python scripts/fetch_assets.py --group training_audio
```

Obtain the AudioLDM2 Diffusers backbone separately (for example `cvssp/audioldm2`) and comply with its model license. No backbone weights or optimizer/latent caches are bundled. See the [checkpoint catalog and model-card template](../checkpoints/README.md). Public LoRA adapters can be downloaded with `--group checkpoints`; filenames describe historical runs and are not a claim that every adapter produced the current study stimuli.

## Main entry points

```bash
python -m audioldm2_slider.train_lora_slider_cluster_noprompt --help
python -m audioldm2_slider.train_tranquil_maniacal --help
python -m audioldm2_slider.train_slider_three_domains --help
python -m audioldm2_slider.generate_slider_evaluation_updated --help
python -m audioldm2_slider.reverse_slider_edits --help
```

The adjective-based calm/angry data are under `data/training/prompt_edits/{calm,angry}/ADJECTIVE/*.wav`. The neutral recordings are separate under `data/training/neutral/`. The historical adjective trainer requires `--dataset_type emotion_adjectives --data_regime unpaired --training_regime prompt`; inspect its remaining options and select identity splits explicitly.

For example, the following selects the archived adjective dataset, not the separate three-domain experiment:

```bash
python -m audioldm2_slider.train_lora_slider_cluster_noprompt \
  --model_path /path/to/audioldm2 \
  --dataset_root data/training/prompt_edits \
  --dataset_type emotion_adjectives \
  --data_regime unpaired \
  --training_regime prompt \
  --out_dir outputs/slider_training
```

`train_tranquil_maniacal.py` and `train_slider_three_domains.py` are newer three-domain recipes with explicit neutral/negative/positive matching. Their suffix conventions are different; do not point them at the adjective tree without preparing the expected triplets. The provided `sbatch files/` demonstrate paired/unpaired and one/two-slider settings. The repository preserves compatibility exports for historical scripts alongside the current dataset implementation.

The training notebooks retain experimental hyperparameters and older model paths for reference. Update paths, model revisions, rank, diffusion step count and dataset selection for the experiment you intend to reproduce. GPU training was not rerun as part of repository packaging.

The Conda recipe was checked with a dry-run solve; pip dependencies were separately resolved without installation on the existing Python 3.10 host environment. These checks do not establish a tested GPU-training run or a fully installed Python 3.11 environment.
