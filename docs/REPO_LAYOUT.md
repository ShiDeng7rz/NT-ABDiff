# Repository Layout

## Core Source Files

- `train.py`
- `diffab/models/diffab_new.py`
- `diffab/modules/common/armab.py`
- `diffab/datasets/sabdab.py`
- `diffab/utils/retrieval.py`
- `diffab/tools/build_retrieval_bank.py`
- `diffab/tools/filter_retrieval_bank.py`
- `diffab/tools/runner/design_for_testset.py`
- `diffab/tools/eval/run.py`

## Configs

- `configs/train/codesign_single_retrieval_gate.yml`
- `configs/train/codesign_single_retrieval_nogate.yml`
- `configs/test/codesign_single.yml`
- `configs/test/codesign_single_retrieval_smoke.yml`

## Utility Scripts

- `scripts/mmseqs_h3_template_pipeline.py`
- `scripts/export_ranked_templates_tables.py`
- `scripts/find_top8_cdrh3_by_framework.py`
- `scripts/inspect_retrieval_bank.py`
- `scripts/pick_retrieval_gate_checkpoint.py`
- `scripts/eval_run.py`
- `scripts/run_eval_no_energy.sh`
- `scripts/run_test_108000_retrieval.sh`
- `scripts/run_test_330000_retrievalA.sh`

## Data

- `data/raw/`
  - `sabdab_all.json`
  - `sabdab_summary_all.tsv`
  - `sabdab_CA-only-pdb.json`
- `data/derived/`
  - ranked template JSON outputs
  - `top8_cdrh3_by_framework.json`
  - `top8_cdrh3_by_framework.tsv`
  - `mmseqs_h3_templates/`
- `data/pdb/`
  - local PDB subset from the workspace

## Not Intended for Version Control

- `tmp_pull/`
  - temporary files copied from the remote training machine
- `artifacts/`
  - accidental duplicates or one-off leftovers kept outside the main source tree
