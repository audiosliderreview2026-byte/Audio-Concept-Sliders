#!/bin/bash
#SBATCH --job-name=unpair_1slider
#SBATCH --partition=gpu
#SBATCH --exclude=6000-96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=40:00:00

#SBATCH --output="/datasets/expes/etienne.bost/training_new/logs/unpair_1slider_%j.out"
#SBATCH --error="/datasets/expes/etienne.bost/training_new/logs/unpair_1slider_%j.err"

set -eo pipefail

BASE=/datasets/expes/etienne.bost
TRAINING_ROOT="$BASE/training_new"
PROJECT="$TRAINING_ROOT/audioldm2_slider"
SCRIPT="$PROJECT/train_tranquil_maniacal.py"
MODEL="$BASE/models/audioldm2"

# ============================================================
# EDIT THIS if needed
# Expected subfolders by default:
#   tranquil/
#   neutral/
#   maniacal/
# ============================================================
DATASET="$BASE/filtered_maniacal_tranquil"

source ~/.bashrc
conda activate "$BASE/conda_envs/audioldm2"

export PYTHONPATH="$TRAINING_ROOT:${PYTHONPATH:-}"
export TMPDIR="$BASE/tmp"
export PIP_CACHE_DIR="$BASE/pip_cache"
export HF_HOME="$BASE/hf_home"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$TMPDIR"

OUT="$TRAINING_ROOT/experiments/tranquil_maniacal/unpaired_one_slider"
mkdir -p "$OUT" "$TRAINING_ROOT/logs"

srun python "$SCRIPT" \
    --data_regime unpaired \
    --axis tranquil_maniacal \
    --prompt_target "" \
    --prompt_neutral "" \
    --prompt_tranquil "tranquil footsteps" \
    --prompt_maniacal "maniacal footsteps" \
    --out_dir "$OUT" \
    --model_path "$MODEL" \
    --dataset_root "$DATASET" \
    --train_steps 200 \
    --train_cfg_scale 3.5 \
    --num_epochs 200 \
    --lr_lora 1e-4 \
    --lora_rank 8 \
    --lora_alpha 1.0 \
    --lora_dropout 0.0 \
    --target_audio_length_s 10.0 \
    --max_new_tokens 8 \
    --val_fraction 0.1 \
    --split_seed 0 \
    --max_train_identities 200 \
    --max_val_identities 40 \
    --checkpoint_every 1 \
    --seed 42
