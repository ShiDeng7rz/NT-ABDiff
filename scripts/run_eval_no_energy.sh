#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$1"
RAY_TMP="${2:-}"

source /home/nfs05/anaconda3/etc/profile.d/conda.sh
conda activate lps-menu

cd /home/nfs06/liups/diffab-main
if [ -n "$RAY_TMP" ]; then
  mkdir -p "$RAY_TMP"
  python -m diffab.tools.eval --root "$ROOT_DIR" --no_energy --ray_tmp "$RAY_TMP"
else
  python -m diffab.tools.eval --root "$ROOT_DIR" --no_energy
fi
