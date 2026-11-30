# Logging and run folders

*Draft.* Every run is recoverable: its command, its commit, its output and everything it wrote.

`se fm train` (one run per seed/config of a sweep) and `se run` give every run its own folder,
`results/runs/<id>__<train|eval>__<flags>/`, and write everything the run produces into it. The id counts up, and the
folder name lists the flags that differ from their default (`key=value`, `+` between list items; output paths are left
out). `run.log` holds the output while still printing it, starting with the full command and git commit and ending with
a `# finished:` line holding status and duration.

```text
results/runs/0095__eval__input=maccs_models=ridge_nfolds=3/
    run.log            # always
    results.md         # always: the full-width result tables (--output-md redirects it)
    predictions.csv    # --predictions-out
    folds.csv          # --folds-out
    plots/             # --plots
    member_predictions.csv   # --member-predictions-out
```

`--member-predictions-out` (with `--nfolds`) saves one row per molecule per fitted model (`smiles, target, model,
input, seed, fold, role, y_true, y_pred`), where `role` is `fit` for the rows that model was trained on and `holdout`
for the fold it was held out of. The `holdout` rows are exactly what an affine recalibration is fitted on, so any
post-hoc calibration can be refitted from the CSV without retraining anything. It is off by default, since predicting
on the fit rows is extra inference and the file grows with models x inputs x targets x seeds x folds.

Flags that write a file take an optional path: bare (`--predictions-out`) writes the default name in the run folder,
and with a path it writes there instead. `se fm train` puts its checkpoints and metrics in the run folder too, unless
`--output-dir` names somewhere else. Logs from before run folders existed are flat `.log` files; `se logs list` still
reads them, and `se logs list --migrate` moves them into folders.

```bash
se logs                          # the most recent runs (a bare `logs` lists)
se logs list -n 20               # the newest 20
se logs show RUN_ID              # one run: its command, commit, status and the end of its output
se logs show RUN_ID --tail 100   # more of its output
se logs list --eval              # only `run` runs
se logs list --train             # only `fm train` runs
se logs list --migrate           # move pre-run-folder .log files into folders
```
