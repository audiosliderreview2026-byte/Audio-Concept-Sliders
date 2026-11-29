#!/bin/bash
#SBATCH --job-name=slider_eval_12
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=40:00:00
#SBATCH --array=0-11%12
#SBATCH --output=/datasets/expes/etienne.bost/training_new/logs/slider_eval_12_%A_%a.out
#SBATCH --error=/datasets/expes/etienne.bost/training_new/logs/slider_eval_12_%A_%a.err

set -eo pipefail

BASE=/datasets/expes/etienne.bost
TRAINING_ROOT="$BASE/training_new"
PROJECT="$TRAINING_ROOT/audioldm2_slider"
SCRIPT="$PROJECT/generate_all_regime_rank_edits.py"
MODEL="$BASE/models/audioldm2"

# ============================================================
# EDIT THESE THREE PATHS
# ============================================================

# A small folder containing the real test WAVs.
INPUT_DIR="$BASE/slider_evaluation/test_sounds"

# Expected hierarchy:
#   EXPERIMENTS_ROOT/
#     paired_one_slider/rank8/...
#     paired_one_slider/rank16/...
#     paired_one_slider/rank32/...
#     unpaired_one_slider/rank8/...
#     ...
#     paired_two_sliders/rank8/tranquil_neutral/...
#     paired_two_sliders/rank8/neutral_maniacal/...
#     ...
EXPERIMENTS_ROOT="$TRAINING_ROOT/experiments/tranquil_maniacal"

# Exactly 12 output folders will be created:
#   <regime>/rank8, <regime>/rank16, <regime>/rank32
OUTPUT_ROOT="$BASE/slider_evaluation/tranquil_maniacal_12way"

# ============================================================
# Environment
# ============================================================

source ~/.bashrc
conda activate "$BASE/conda_envs/audioldm2"

export PYTHONPATH="$TRAINING_ROOT:${PYTHONPATH:-}"
export TMPDIR="$BASE/tmp"
export PIP_CACHE_DIR="$BASE/pip_cache"
export HF_HOME="$BASE/hf_home"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$TMPDIR" "$TRAINING_ROOT/logs" "$OUTPUT_ROOT"

# ============================================================
# Map the 12 array tasks to 4 regimes x 3 ranks
# ============================================================

REGIMES=(
  paired_one_slider
  unpaired_one_slider
  paired_two_sliders
  unpaired_two_sliders
)
RANKS=(8 16 32)

REGIME_INDEX=$(( SLURM_ARRAY_TASK_ID / 3 ))
RANK_INDEX=$(( SLURM_ARRAY_TASK_ID % 3 ))

REGIME="${REGIMES[$REGIME_INDEX]}"
RANK="${RANKS[$RANK_INDEX]}"

echo "============================================================"
echo "12-way slider evaluation"
echo "============================================================"
echo "Job:          $SLURM_ARRAY_JOB_ID"
echo "Task:         $SLURM_ARRAY_TASK_ID"
echo "Node:         $(hostname)"
echo "Regime:       $REGIME"
echo "LoRA rank:    $RANK"
echo "Input:        $INPUT_DIR"
echo "Experiments:  $EXPERIMENTS_ROOT"
echo "Output root:  $OUTPUT_ROOT"
echo "============================================================"

nvidia-smi

# Fail early with an informative message if this PyTorch build cannot execute
# kernels for the allocated GPU architecture. This is especially relevant for
# newer Blackwell / sm_120 RTX PRO 6000 nodes.
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
x = torch.ones(1, device="cuda")
print("CUDA smoke test:", (x + 1).item())
PY

srun python "$SCRIPT" \
    --model_path "$MODEL" \
    --experiments_root "$EXPERIMENTS_ROOT" \
    --regime "$REGIME" \
    --rank "$RANK" \
    --input_dir "$INPUT_DIR" \
    --output_root "$OUTPUT_ROOT" \
    --num_edits_per_sound 30 \
    --student_df 3.0 \
    --student_scale 5.0 \
    --student_center 0.0 \
    --seed 46 \
    --steps 200 \
    --cfg_scale 1.0 \
    --max_new_tokens 8 \
    --audio_length_s 10.0 \
    --invert_prompt "footsteps" \
    --lora_alpha 1.0 \
    --lora_dropout 0.0
