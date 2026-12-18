#!/bin/bash
# Pulls the job image.
# Submitted by the poller: sbatch ... image.sbatch IMAGE_URI SIF
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
mkdir -p "$(dirname "$2")"
APPTAINER_TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/apptainer-tmp.XXXXXX")
export APPTAINER_TMPDIR
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
export APPTAINER_DOCKER_USERNAME=_json_key
APPTAINER_DOCKER_PASSWORD=$(cat "$GOOGLE_APPLICATION_CREDENTIALS")
export APPTAINER_DOCKER_PASSWORD
apptainer pull --force "$2.part" "docker://$1"
mv "$2.part" "$2"
