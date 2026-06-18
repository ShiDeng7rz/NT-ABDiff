#!/usr/bin/env bash
set -euo pipefail

source /home/nfs05/anaconda3/etc/profile.d/conda.sh
conda activate lps-menu

cd /home/nfs06/liups/diffab-main

for i in $(seq 0 18); do
  python -m diffab.tools.runner.design_for_testset "$i" \
    -c /home/nfs06/liups/diffab-main/configs/test/codesign_single.yml \
    -m /home/nfs06/liups/diffab-main/logsnew/retrieval_nogate/codesign_single_retrieval_nogate_2026_04_09__05_55_14_retrieval_nogate/checkpoints/108000.pt \
    -cdr retrieval \
    -n 4 \
    --retrieval_path /home/nfs06/liups/diffab-main/data/processed/retrieval_ctx_top64_vh_hard_p80_len0_top4_deduph3/test_retrieval_hard_top4.json \
    -b 16 \
    -d cuda:0 \
    -o /home/nfs06/liups/diffab-main/results_retrieval_nogate_test_108000
done
