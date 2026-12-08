# Project conventions

- Use Python 3.12.5 and write documentation, comments, and docstrings in English.
- Use YAML ticker groups for MRVL, GEV, and peer experiments. Keep held-out stocks out of training, preprocessing fit, and validation in cross-stock runs.
- Keep experimental choices in YAML. Mark unresolved research choices as TBD and resolve them before running experiments.
- Keep features causal, fit preprocessing on training data only, and purge samples whose future label windows cross split boundaries.
- Use validation data for tuning and reserve test data for final comparisons on common dates.
- Record seeds, device, resolved dependency versions, data provenance, and checkpoint provenance for each run.
- Keep datasets, checkpoints, and temporary results local. Track approved publication outputs under results/. Ask for approval before committing or pushing.
