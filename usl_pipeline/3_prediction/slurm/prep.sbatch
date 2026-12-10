#!/bin/bash
# Downloads the model and inputs and builds every chunk's model input.
# Submitted by the poller: sbatch ... prep.sbatch RUN_DIR IMAGE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
exec "$CIQ_CODE_DIR/usl_pipeline/3_prediction/slurm/in_image.sh" "$2" prep "$1"
