#!/bin/bash
# Mosaics the 9 scenarios, uploads them and ends the request.
# Submitted by the poller: sbatch ... publish.sbatch RUN_DIR IMAGE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
set -euo pipefail
exec "$CIQ_CODE_DIR/usl_pipeline/3_prediction/slurm/in_image.sh" "$2" publish "$1"
