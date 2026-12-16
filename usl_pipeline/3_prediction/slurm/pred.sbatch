#!/bin/bash
# Predicts one rainfall scenario; the array index is the scenario number.
# Submitted by the poller: sbatch --array=1-9 ... pred.sbatch RUN_DIR IMAGE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
exec "$CIQ_CODE_DIR/usl_pipeline/3_prediction/slurm/in_image.sh" --nv "$2" \
  predict "$1"
