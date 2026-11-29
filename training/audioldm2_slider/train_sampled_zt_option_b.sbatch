#!/bin/bash
#SBATCH --job-name=slider_zt_B
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output="logs/slider_zt_B_%j.out"
#SBATCH --error="logs/slider_zt_B_%j.err"
set -eo pipefail

source ~/.bashrc
conda activate /datasets/expes/etienne.bost/conda_envs/audioldm2

export BASE=/datasets/expes/etienne.bost
export TMPDIR=$BASE/tmp
export PIP_CACHE_DIR=$BASE/pip_cache
export HF_HOME=$BASE/hf_home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$BASE/logs"

PROJECT=$BASE/audioldm2_slider
SCRIPT=$BASE/train_lora_slider_cluster_noprompt.py
MODEL=$BASE/models/audioldm2
OUT_DIR=$BASE/slider_training/sampled_zt_option_b
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
mkdir -p "$OUT_DIR"

nvidia-smi

srun python "$SCRIPT" \
  --model_path "$MODEL" \
  --synthetic_mode option_b \
  --prompt_neutral "footsteps" \
  --prompt_positive "maniacal footsteps" \
  --prompt_negative "tranquil footsteps" \
  --train_steps 200 \
  --train_cfg_scale 3.5 \
  --target_audio_length_s 10.0 \
  --max_new_tokens 8 \
  --lora_rank 8 \
  --lora_alpha 1.0 \
  --lora_dropout 0.0 \
  --num_epochs 100 \
  --lr_lora 1e-4 \
  --separation_loss_weight 1.0 \
  --separation_margin 0.0 \
  --synthetic_train_samples_per_epoch 200 \
  --synthetic_val_samples 20 \
  --synthetic_seed 46 \
  --synthetic_direction_scale 1.0 \
  --out_dir "$OUT_DIR"

# Optional asymmetric neutral-anchored objective (OFF by default):
# add: --synthetic_two_sided_neutral
