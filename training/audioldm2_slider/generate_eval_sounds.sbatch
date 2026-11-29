#!/bin/bash
#SBATCH --job-name=slider_eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=40:00:00

# 30 original sounds -> one original per array task
# %10 means at most 10 tasks/GPU jobs running simultaneously.
# Increase/decrease according to cluster availability.
#SBATCH --array=0-29%10

#SBATCH --output="logs/slider_eval_%A_%a.out"
#SBATCH --error="logs/slider_eval_%A_%a.err"

set -eo pipefail


# ============================================================
# Environment
# ============================================================

source ~/.bashrc
conda activate /datasets/expes/etienne.bost/conda_envs/audioldm2

export BASE=/datasets/expes/etienne.bost

export TMPDIR=$BASE/tmp
export PIP_CACHE_DIR=$BASE/pip_cache
export HF_HOME=$BASE/hf_home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub

# Everything is already downloaded.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$TMPDIR"
mkdir -p "$BASE/logs"


# ============================================================
# Project / model
# ============================================================

PROJECT=$BASE/AudioLDM2

SCRIPT=$BASE/generate_slider_evaluation.py

MODEL=$BASE/models/audioldm2


# ============================================================
# Inputs
# ============================================================

# Folder containing exactly the 30 original footstep WAVs.
INPUT_DIR=$BASE/slider_evaluation/originals_plugin

# Change this to the checkpoint you want to evaluate.
LORA_CHECKPOINT=$BASE/slider_training/angry_calm/lora_best.pt


# ============================================================
# Output
# ============================================================

OUTPUT_DIR=$BASE/slider_evaluation/edits

mkdir -p "$OUTPUT_DIR"

export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"


# ============================================================
# Sanity check
# ============================================================

echo "============================================================"
echo "Slider evaluation generation"
echo "============================================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Array job:    $SLURM_ARRAY_JOB_ID"
echo "Array task:   $SLURM_ARRAY_TASK_ID"
echo "Node:         $(hostname)"
echo "Python:       $(which python)"
echo ""
echo "Model:        $MODEL"
echo "Checkpoint:   $LORA_CHECKPOINT"
echo "Input:        $INPUT_DIR"
echo "Output:       $OUTPUT_DIR"
echo "============================================================"

nvidia-smi


# ============================================================
# Generate
# ============================================================

srun python "$SCRIPT" \
    --model_path "$MODEL" \
    --lora_checkpoint "$LORA_CHECKPOINT" \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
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
    --lora_rank 8 \
    --lora_alpha 1.0 \
    --lora_dropout 0.0 \
    --num_shards 30 \
    --shard_index "$SLURM_ARRAY_TASK_ID"