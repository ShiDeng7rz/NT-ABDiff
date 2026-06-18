# Data and Redistribution Note

This export contains raw and derived data files copied from the current working workspace.

Before pushing this repository to a public GitHub repository, verify:

1. Whether `sabdab_all.json`, `sabdab_summary_all.tsv`, and related derived files can be redistributed publicly.
2. Whether the PDB subset under `data/pdb/` can be bundled directly in the repository.
3. Whether any derived retrieval-bank outputs should instead be distributed as release assets rather than committed into the main branch.

If you are unsure, a conservative option is:

- keep the code public,
- move the larger data files to a private bucket or GitHub Release,
- and keep only small examples plus download/build instructions in the repository.
