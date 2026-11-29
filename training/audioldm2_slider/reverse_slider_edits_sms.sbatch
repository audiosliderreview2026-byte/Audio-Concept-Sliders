#!/bin/bash
#SBATCH --job-name=reverse_slider
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40-48:1
#SBATCH --mem=64G
#SBATCH --time=40:00:00
#SBATCH --array=0-7%8
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

BASE=/datasets/expes/etienne.bost
DEFAULT_STIMULI="$BASE/slider_evaluation/stimulis"

# With no arguments, render the staged RMS dataset on eight GPUs.
# For scoring and smoke runs, override the array with --array=0.
if (( $# == 0 )); then
    set -- render "$DEFAULT_STIMULI/rms_matched_10s_edits_v1" "$DEFAULT_STIMULI" \
        "$BASE/slider_evaluation/reverse_rms_matched_10s_v1"
elif (( $# < 4 )); then
    echo "Usage: $0 render|score EDITS STIMULI_ROOT OUTPUT [options]" >&2
    exit 2
fi
mode=$1
edits=$2
stimuli=$3
output=$4
shift 4

TRAINING_ROOT="${TRAINING_ROOT:-$BASE/training_new}"
PYTHON="${AUDIOLDM2_PYTHON:-$BASE/conda_envs/audioldm2/bin/python}"
SCRIPT="$TRAINING_ROOT/audioldm2_slider/reverse_slider_edits.py"

export PYTHONPATH="$TRAINING_ROOT:${PYTHONPATH:-}"
export TMPDIR="$BASE/tmp"
export HF_HOME="${HF_HOME:-$BASE/hf_home}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR"

options=()
case "$mode" in
    render)
        count=${SLURM_ARRAY_TASK_COUNT:-1}
        if (( ${SLURM_ARRAY_TASK_MIN:-0} != 0 || ${SLURM_ARRAY_TASK_MAX:-0} != count - 1 )); then
            echo "Use a contiguous zero-based Slurm array, e.g. --array=0-7%8" >&2
            exit 2
        fi
        options=(
            --model-path "$BASE/models/audioldm2"
            --experiments-root "$TRAINING_ROOT/experiments/tranquil_maniacal"
            --num-shards "$count"
            --shard-index "${SLURM_ARRAY_TASK_ID:-0}"
        )
        ;;
    score)
        if (( ${SLURM_ARRAY_TASK_COUNT:-1} != 1 )); then
            echo "Submit scoring with --array=0 after rendering completes" >&2
            exit 2
        fi
        ;;
    *)
        echo "Expected render or score, got $mode" >&2
        exit 2
        ;;
esac

exec "$PYTHON" -u "$SCRIPT" "$mode" --edits "$edits" --stimuli-root "$stimuli" \
    --output "$output" "${options[@]}" "$@"
