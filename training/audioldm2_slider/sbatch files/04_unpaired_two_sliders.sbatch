#!/bin/bash
#SBATCH --job-name=unpair_2slider
#SBATCH --partition=gpu
#SBATCH --exclude=6000-96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=40:00:00

#SBATCH --output="/datasets/expes/etienne.bost/training_new/logs/unpair_2slider_%j.out"
#SBATCH --error="/datasets/expes/etienne.bost/training_new/logs/unpair_2slider_%j.err"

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

ROOT_OUT="$TRAINING_ROOT/experiments/tranquil_maniacal/unpaired_two_sliders"
OUT_TN="$ROOT_OUT/tranquil_neutral"
OUT_NM="$ROOT_OUT/neutral_maniacal"
SHARED_CACHE="$ROOT_OUT/z0_cache"
mkdir -p "$OUT_TN" "$OUT_NM" "$SHARED_CACHE" "$TRAINING_ROOT/logs"

echo "=== Slider 1/2: tranquil <-> neutral ==="
srun python "$SCRIPT" \
    --data_regime unpaired \
    --axis tranquil_neutral \
    --prompt_target "" \
    --prompt_neutral "" \
    --prompt_tranquil "tranquil footsteps" \
    --prompt_neutral_endpoint "footsteps" \
    --prompt_maniacal "maniacal footsteps" \
    --cache_dir "$SHARED_CACHE" \
    --out_dir "$OUT_TN" \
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

echo "=== Slider 2/2: neutral <-> maniacal ==="
srun python "$SCRIPT" \
    --data_regime unpaired \
    --axis neutral_maniacal \
    --prompt_target "" \
    --prompt_neutral "" \
    --prompt_tranquil "tranquil footsteps" \
    --prompt_neutral_endpoint "footsteps" \
    --prompt_maniacal "maniacal footsteps" \
    --cache_dir "$SHARED_CACHE" \
    --out_dir "$OUT_NM" \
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
