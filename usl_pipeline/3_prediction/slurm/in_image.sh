#!/bin/bash
# Runs `python -m prediction ARGS...` in the image, with the code from the host
# checkout.
#   in_image.sh [--nv] IMAGE ARGS...
set -euo pipefail

nv=()
if [[ "${1:-}" == --nv ]]; then
  nv=(--nv)
  shift
fi
image=$1
shift
code=${CIQ_CODE_DIR:?}

opts=(
  --bind "$code:$code:ro"
  --bind "${CIQ_ROOT:?}"
  --env "PYTHONPATH=$code/usl_pipeline/3_prediction:$code/usl_pipeline/usl_lib:$code/usl_models"
  --env PYTHONUNBUFFERED=1
)
if [[ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]]; then
  opts+=(--bind "$GOOGLE_APPLICATION_CREDENTIALS:$GOOGLE_APPLICATION_CREDENTIALS:ro")
  opts+=(--env "GOOGLE_APPLICATION_CREDENTIALS=$GOOGLE_APPLICATION_CREDENTIALS")
fi
if [[ -n "${TMPDIR:-}" ]]; then
  opts+=(--bind "$TMPDIR" --env "TMPDIR=$TMPDIR")
fi
for var in SLURM_JOB_ID SLURM_ARRAY_TASK_ID SLURM_CPUS_PER_TASK SLURMD_NODENAME \
  CUDA_CACHE_PATH CUDA_CACHE_MAXSIZE TF_DETERMINISTIC_OPS TF_CUDNN_USE_AUTOTUNE; do
  if [[ -n "${!var:-}" ]]; then
    opts+=(--env "$var=${!var}")
  fi
done

exec apptainer exec --cleanenv "${nv[@]}" "${opts[@]}" "$image" \
  python -m prediction "$@"
