#!/usr/bin/env bash
# Build the working folder the scripts expect: every folder of phdwm/, experiments/ (and experiments/ablations/) and extra/
# is linked as $DINO_WORK/results/<name>, and dino_wm/ as $DINO_WORK/thread0-clothsize.
# usage: DINO_WORK=/path/to/work bash scripts/setup_workdir.sh
set -euo pipefail
: "${DINO_WORK:?set DINO_WORK}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DINO_WORK/results"
for group in phdwm experiments experiments/ablations extra; do
  for d in "$REPO/$group"/*/; do
    name="$(basename "$d")"
    [ "$group/$name" = "experiments/ablations" ] && continue   # a group, not an experiment
    [ "$name" = "__pycache__" ] && continue
    [ "$group/$name" = "phdwm/core" ] && name="phdwm"   # the scripts find the model code as results/phdwm
    [ -e "$DINO_WORK/results/$name" ] || ln -s "$d" "$DINO_WORK/results/$name"
  done
done
[ -e "$DINO_WORK/thread0-clothsize" ] || ln -s "$REPO/dino_wm" "$DINO_WORK/thread0-clothsize"
echo "linked into $DINO_WORK"
