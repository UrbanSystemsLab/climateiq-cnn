#!/bin/bash
# Runs `python -m prediction ARGS...` from this checkout, for stage3-cron.sh.
set -eo pipefail

code=$(cd "$(dirname "$0")/../../.." && pwd)
stage3=$code/usl_pipeline/3_prediction
export CIQ_CODE_DIR=$code
export PYTHONPATH=$stage3:$code/usl_pipeline/usl_lib
export PYTHONDONTWRITEBYTECODE=1

# Cron's PATH may lack Slurm and Apptainer.
login_path=$(bash -lc 'echo "$PATH"' </dev/null 2>/dev/null | tail -n 1) || true
export PATH=$PATH${login_path:+:$login_path}

requirements=$stage3/requirements-host.txt
venv=$HOME/climateiq/venv-$(cksum <"$requirements" | cut -d' ' -f1)
if ! "$venv/bin/python" -c 'import google.cloud.storage' 2>/dev/null; then
  uv=$HOME/climateiq/uv-0.13.16
  if [[ ! -x "$uv" ]]; then
    tgz=$(mktemp)
    curl -fsSL -o "$tgz" https://github.com/astral-sh/uv/releases/download/0.13.16/uv-x86_64-unknown-linux-gnu.tar.gz
    echo "26978cb79bfc8ce241cbe9d991003bd83a261c4e585d54c8a02901ee4783f806  $tgz" |
      sha256sum -c --quiet
    tar -xzOf "$tgz" uv-x86_64-unknown-linux-gnu/uv >"$uv.part"
    chmod +x "$uv.part"
    mv "$uv.part" "$uv"
    rm "$tgz"
  fi
  rm -rf "$venv"
  "$uv" --no-cache venv -q --python 3.11 "$venv"
  "$uv" --no-cache pip install -q --python "$venv/bin/python" -r "$requirements"
fi

exec "$venv/bin/python" -m prediction "$@"
