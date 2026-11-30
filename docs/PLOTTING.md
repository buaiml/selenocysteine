# Plotting

*Draft.*

`evaluate-models --plots KIND [KIND ...]` writes diagnostic PNGs, one per target and model (or per
ensemble where there is one), into `plots/` in the run folder (`--plots-dir` moves them).

| Kind | What it shows |
|---|---|
| `train-test` | the train label distribution overlaid with the predictions on the blinded set — the first look at whether a model is predicting into the right range |
| `heldout-skew` | predicted vs experimental on the validation split, so systematic over- or under-prediction is visible |
| `affine` | the out-of-fold predictions before and after the affine map, with each cloud's trend line. Needs `--nfolds`. Asking for it alone fits the map for the plot without applying it to the scores (see [ENSEMBLING.md](ENSEMBLING.md)) |

`--plots-terminal` also draws them in the terminal as a grid, targets across and model/input combinations
down. It uses inline images where the terminal supports them (kitty, WezTerm, ghostty, iTerm2) and falls
back to text plots (`plotext`) wrapped to the terminal width anywhere else.

```bash
evaluate-models --input rdkit --models xgboost --plots train-test heldout-skew
evaluate-models --input rdkit --models xgboost --nfolds 5 --plots affine --plots-terminal
```

`--plots train-test` computes blind-set predictions, so a run asking for it also writes the sibling
`<stem>.blind.csv` beside `--predictions-out`.

## Redrawing without refitting

`plot-results` reads a saved `--predictions-out` CSV (and its `.blind.csv` sibling where a kind needs it)
and redraws, so changing a figure costs no training time. With no `--plots`, it draws every kind the
available columns support.

```bash
plot-results results/runs/0095__eval__.../predictions.csv
plot-results predictions.csv --plots heldout-skew
```

## Adding a plot

Plot kinds live in `src/models/plots.py`: add the drawing function and its name to `PLOT_KINDS`, and both
`evaluate-models --plots` and `plot-results` pick it up. `usable_kinds` decides which kinds a given CSV
has the columns for.

*Open to suggestions for more plots — prediction/residual correlation across runs is the next one.*
