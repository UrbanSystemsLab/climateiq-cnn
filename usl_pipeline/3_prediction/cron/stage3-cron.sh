#!/bin/bash
# Runs one ClimateIQ flood prediction pass on NYU Torch. Crontab line:
#   */15 * * * * /bin/bash $HOME/climateiq/bin/stage3-cron.sh
#
# Downloads the newest commit of the repository below and runs its poller, which
# submits Slurm jobs for requests queued in Google Cloud Storage. If that commit
# fails, the last one that worked runs instead.
#
# With arguments, runs `python -m prediction ARGS...`, e.g. stage3-cron.sh status
#
# Settings: ~/climateiq/torch.env    Log: ~/climateiq/cron.log
# To stop:  touch ~/climateiq/PAUSE
set -o pipefail

if [[ "$CIQ_CLEAN" != 1 ]]; then
  exec env -i CIQ_CLEAN=1 HOME="$HOME" USER="${USER:-$(id -un)}" \
    PATH=/usr/local/bin:/usr/bin:/bin GIT_TERMINAL_PROMPT=0 \
    GIT_CONFIG_GLOBAL=/dev/null /bin/bash "$0" "$@"
fi

base=$HOME/climateiq
script=usl_pipeline/3_prediction/cron/pass.sh
# shellcheck disable=SC1091
. "$base/torch.env" || exit 1
repo=https://github.com/UrbanSystemsLab/climateiq-cnn.git
ref=${CIQ_REF:-main}

say() { echo "$(date -u +%FT%TZ) $*"; }

# Prints a branch's newest commit, or nothing if the branch doesn't exist.
head_of() { timeout 60 git ls-remote "$repo" "refs/heads/$1" | cut -f1; }

# Downloads the newest commit to releases/<sha> and prints the sha.
download() {
  local sha tmp
  sha=$(head_of "$ref") || return 1
  [[ -n "$sha" ]] || sha=$(head_of main) || return 1
  [[ -n "$sha" ]] || return 1
  if [[ ! -f "$base/releases/$sha/$script" ]]; then
    tmp=$(mktemp -d "$base/releases/.new.XXXXXX") || return 1
    if ! { git init -q "$tmp" &&
      timeout 180 git -C "$tmp" fetch -q --depth 1 "$repo" "$sha" 9>&- &&
      git -C "$tmp" checkout -q --detach FETCH_HEAD &&
      [[ -f "$tmp/$script" ]] &&
      rm -rf "$base/releases/$sha" &&
      mv "$tmp" "$base/releases/$sha"; }; then
      rm -rf "$tmp"
      return 1
    fi
  fi
  echo "$sha"
}

run() {
  local release=$base/releases/$1
  shift
  touch "$release"
  timeout -k 30 10m /bin/bash "$release/$script" "$@" 9>&-
}

main() {
  local good newest sha rc
  mkdir -p "$base/releases"
  good=$(cat "$base/good" 2>/dev/null)
  [[ -f "$base/releases/$good/$script" ]] || good=

  if [[ $# -gt 0 ]]; then
    sha=${good:-$(download)}
    [[ -n "$sha" ]] || exit 1
    run "$sha" "$@"
    exit
  fi

  [[ -e "$base/PAUSE" ]] && exit 0
  find "$base" -maxdepth 1 -name cron.log -size +5M -exec mv {} {}.1 \;
  exec >>"$base/cron.log" 2>&1
  exec 9>"$base/cron.lock"
  flock -n 9
  if [[ $? == 1 ]]; then
    say "another pass is running"
    exit 0
  fi

  newest=$(download) || say "can't download $ref from $repo"
  sha=${newest:-$good}
  [[ -n "$sha" ]] || exit 1
  run "$sha" poll
  rc=$?
  say "release ${sha:0:12}: exit code $rc"
  if [[ $rc == 0 ]]; then
    [[ "$sha" == "$good" ]] || echo "$sha" >"$base/good"
  elif [[ -n "$good" && "$good" != "$sha" ]]; then
    run "$good" poll
    rc=$?
    say "last good release ${good:0:12}: exit code $rc"
  fi
  find "$base/releases" -mindepth 1 -maxdepth 1 -mtime +14 -exec rm -rf {} +
  exit $rc
}

main "$@"
