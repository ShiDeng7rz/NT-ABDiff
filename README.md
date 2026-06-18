# DiffAb Retrieval Experiments Package

This directory is a cleaned export of the retrieval-related code and data used for the DiffAb rebuttal experiments.

This work is based on the original DiffAb codebase. The files included here are the retrieval-related modifications, experiment configs, and supporting data/scripts extracted from a working `diffab-main` tree rather than a standalone reimplementation.

## What Is Included

- `diffab/`
  - Retrieval-aware model and runtime code pulled from the working `diffab-main` tree and modified on top of DiffAb.
- `configs/`
  - Training and test configs for retrieval-gate and retrieval-no-gate runs.
- `scripts/`
  - Utility scripts used to build retrieval banks, inspect outputs, export tables, and run evaluation helpers.
- `data/raw/`
  - Raw SAbDab-derived JSON/TSV files used by the retrieval scripts in this workspace.
- `data/derived/`
  - Ranked template outputs and MMseqs helper files generated for the rebuttal experiments.
- `data/pdb/`
  - Small PDB subset currently present in this workspace.
- `artifacts/`
  - Non-essential leftovers kept out of the main source tree.

## Retrieval Bank Variants

This package includes code and configs for two realistic retrieval settings:

1. Retrieval A: realistic train-only retrieval without the hard `pident >= 80` filter.
2. Retrieval B: hard-filter retrieval with:
   - same CDRH3 length
   - non-H3 context `pident >= 80`
   - H3 deduplication

The relevant builder/filter code is under:

- `diffab/tools/build_retrieval_bank.py`
- `diffab/tools/filter_retrieval_bank.py`
- `diffab/utils/retrieval.py`

## Notes Before Publishing

- This repository is an adaptation built on top of DiffAb, not an original from-scratch codebase. Keep the upstream attribution in any public release.
- This export is currently about 53 MB, so it is small enough for a normal GitHub repository.
- If the repository will be public, verify that redistribution of SAbDab-derived data and copied PDB files is allowed for your intended use.
- Training logs and checkpoints are intentionally not included as first-class tracked content here.

## Upstream Attribution

- Original project: DiffAb
- This package contains retrieval-related modifications and experiment assets built on top of that upstream codebase.
- If you make this repository public, add the appropriate citation, license notice, and upstream repository link according to the original DiffAb release.

## Recommended GitHub Workflow

From this directory:

```bash
git init
git add .
git commit -m "Initial retrieval experiment export"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Suggested Next Cleanup

- Add a project-level license file after confirming the upstream licensing situation.
- Add a proper environment file if you want third parties to run the code directly.
- If you later decide to publish the full `diffab-main` project, merge these files back into a clean clone instead of using this export as the canonical training repo.
