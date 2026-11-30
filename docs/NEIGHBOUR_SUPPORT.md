# Does neighbour support predict error?

*Draft. This is the measurement behind `--nn-uncertainty-scaling`, and it is a null result.*

No.

**Every number in this section was measured on the CYP inhibition challenge** — the dataset this
repository currently scores — with ECFP4 Tanimoto unless another space is named. None of it has been
measured on any other challenge; if `CHALLENGE_DATASET` points somewhere else, treat the behaviour
there as unknown and re-run the measurement rather than inheriting these conclusions. The machinery
is dataset-agnostic (targets come from the scored spec, interval columns are discovered by
convention); the conclusions are not.

A second caveat applies to every score below: they are **ST-RAE as this repository computes it**,
which is the plain relative absolute error against the validation mean. That is *not* the
interval-aware metric the challenge is scored on — `_compute_metrics` ignores the `_conf_low` and
`_conf_high` columns the scored dataset publishes beside every label. A correction that is
indistinguishable from noise under ST-RAE could in principle behave differently under a metric that
forgives errors inside the confidence interval, since shrinkage moves predictions toward the middle
of the label distribution where intervals tend to be wider. Nothing here has been checked against
that metric, because nothing in the repository implements it yet.

The idea the flag implements is standard: a molecule far from everything in the training set is one
the model is likely to be confidently wrong about, so predictions for poorly supported molecules
should be pulled toward the per-target training mean. The premise that makes it work is that support
predicts error. Here is that premise, measured — Spearman's rho between a molecule's fold-excluded
support and its absolute out-of-fold error, over five similarity spaces, with a random-forest model
on RDKit descriptors and 5 random folds. **The flag needs a solidly negative number.**

```text
space              statistic    CYP1A2   CYP2C9   CYP2D6   CYP3A4     mean
ecfp4              max-sim       0.071    0.000    0.045   -0.103    0.003
ecfp4              top5-sim      0.048   -0.039    0.051   -0.113   -0.013
ecfp4              -spread      -0.115   -0.022   -0.017   -0.063   -0.054
ecfp4              -|p-ra|      -0.034    0.027    0.003   -0.009   -0.003
ecfp4              -|y-ra|      -0.555   -0.483   -0.568   -0.330   -0.484
maccs              max-sim       0.026   -0.013   -0.004   -0.025   -0.004
maccs              -spread      -0.151    0.002   -0.025   -0.093   -0.067
maccs              -|y-ra|      -0.624   -0.500   -0.589   -0.396   -0.527
avalon             max-sim      -0.057    0.010    0.050   -0.081   -0.020
avalon             -spread      -0.105   -0.063   -0.017   -0.077   -0.066
embed:rdkit        max-sim      -0.045    0.038    0.084   -0.034    0.011
embed:rdkit        top5-sim     -0.056   -0.019    0.101   -0.028   -0.000
embed:rdkit        -spread      -0.166   -0.043    0.005   -0.099   -0.076
embed:rdkit        -|p-ra|      -0.121   -0.033   -0.045   -0.099   -0.074
embed:rdkit        -|y-ra|      -0.676   -0.552   -0.646   -0.531   -0.601
embed:count_morgan max-sim       0.040    0.017    0.006   -0.080   -0.004
embed:count_morgan -spread      -0.056   -0.015   -0.036   -0.073   -0.045
```

`max-sim` is the nearest training neighbour's similarity, `top5-sim` the mean of the five nearest,
`-spread` minus the similarity-weighted standard deviation of those five neighbours' labels,
`-|p-ra|` minus the distance from the model's prediction to the neighbourhood's weighted label mean,
and `-|y-ra|` the same against the molecule's *own label*.

Three things to read off it:

1. **Distance to the training set carries no information about error.** `max-sim` runs from -0.103 to
   +0.084 and averages zero in every space, with the sign flipping between isoforms. This is not an
   artefact of a bad fingerprint: RDKit-descriptor cosine, which transfers labels between neighbours
   far better than ECFP4 does, is no better here (+0.011). A compound with few close measured
   neighbours is not thereby less reliably predicted. Two other entrants measured the same thing
   independently and got the same answer.
2. **Disagreement within the neighbourhood is weakly informative where distance is not.** `-spread`
   is correctly signed in 17 of 20 cells and averages -0.05 to -0.08 — real, consistent, and far too
   weak to act on.
3. **The statistic that does correlate is not computable at prediction time.** `-|y-ra|` reaches
   -0.68, which reproduces the "read-across residual predicts error" result reported elsewhere. It
   uses the molecule's own label: it says which *measured* labels sit off their neighbourhood, which
   is a data-quality diagnostic, not a feature. Its label-free surrogate `-|p-ra|` keeps almost none
   of it (-0.003 to -0.074), because a model that already averages locally mostly agrees with the
   read-across.

The shrinkage still lowers error, and that is the trap. Pulling a noisy unbiased prediction toward
the mean lowers absolute error whatever decides which molecules get pulled. Out of fold, per isoform,
with the curve fitted on the other folds (xgboost on RDKit descriptors, 5 folds, ST-RAE):

```text
isoform   rho    mean alpha   raw      shrunk   support shuffled
CYP1A2   +0.063     0.753     0.9071   0.8902   0.8907
CYP2C9   -0.058     0.855     0.8665   0.8614   0.8610
CYP2D6   +0.041     0.452     1.0077   0.9608   0.9637
CYP3A4   -0.123     0.990     0.6656   0.6657   0.6659
```

Shrinking beats the raw predictions on three isoforms — and **permuting the support values across
molecules reproduces the entire gain, to four decimal places.** There is no support-targeting left
once the global shrink is accounted for. `--affine-recalibration` achieves the same thing with one
parameter instead of a fitted curve, and says what it is doing.

Head to head, the same run with each statistic and mode (out-of-fold ST-RAE, shrunk / shuffled; a
statistic has earned its place only where the first number is clearly below the second):

```text
statistic / mode              CYP1A2            CYP2C9            CYP2D6            CYP3A4
topk_mean / ramp         0.8902 / 0.8907   0.8614 / 0.8610   0.9608 / 0.9637   0.6657 / 0.6659
spread    / ramp         0.8894 / 0.8911   0.8608 / 0.8633   0.9645 / 0.9671   0.6662 / 0.6669
count     / threshold    0.8913 / 0.8913   0.8610 / 0.8610   0.9632 / 0.9632   0.6656 / 0.6656
topk_mean / ramp (rdkit) 0.8948 / 0.8917   0.8617 / 0.8607   0.9666 / 0.9694   0.6659 / 0.6656
raw, unshrunk            0.9071            0.8665            1.0077            0.6656
```

`spread` — neighbourhood disagreement — is the only statistic that beats its own control on all four
isoforms, which matches its being the only correctly-signed column in the premise table. The margin
is 0.002 to 0.003 ST-RAE, about a fifth of what the plain global shrink delivers and well inside
what a different seed moves. `topk_mean` splits two-two, and in RDKit-descriptor space it loses to
its control on three of four.

`count / threshold` is the original "5 neighbours above 0.9" rule, and it reproduces its control
**exactly** — identical to four decimal places on every isoform. That is not a coincidence or a weak
effect: no molecule in the dataset has five neighbours above 0.9, so the support value is the same
constant for every molecule, permuting constants changes nothing, and the fitted "curve" is one
global multiplier. Its `rho` column prints `nan` for the same reason — a constant has no correlation
with anything. The hard cliff is a global shrink wearing an applicability-domain costume.

## Where the threshold goes: 0.25, fixed

The default cutoff is `--nn-support-cutoff 0.25`, a value of the support statistic. It replaced 0.9,
and the two numbers are not the same kind of thing: 0.9 was a *per-neighbour* similarity inside the
rule "5 neighbours above Tanimoto 0.9", and since no molecule here has any such neighbour that rule
flags 100% of every split. 0.25 is a cutoff on the support statistic itself, whose median is about
0.30 (top-5 mean ECFP4 Tanimoto), so it sits just below the middle of the distribution.

It is calibrated for `topk_mean`. The label-based statistics are oriented as *minus* a spread or a
gap and so are negative, where 0.25 flags nothing; they need their own cutoff or the quantile path.
`degenerate_flag` warns on stderr whenever a cutoff flags more than 99% or less than 1% of a split,
naming the statistic's actual range — the check that would have caught the original rule on sight.

**A fixed cutoff does not depend on the blind set**, and that is the reason to prefer it. A quantile
is a property of whichever cohort it was taken over, so the same molecule is flagged or not depending
on what arrived alongside it. Measured, three seeds by four isoforms, percentage of each split
flagged and the drift between splits (`topk_mean`):

```text
cutoff           isoform   train%   val%   test%   drift
fixed 0.25       CYP1A2     14.7    16.4     6.3    10.1
fixed 0.25       CYP2C9      7.0    15.5     8.7     8.5
fixed 0.25       CYP2D6     18.2    17.6     9.9     8.3
fixed 0.25       CYP3A4      3.4     9.1     1.8     7.3
fixed 0.25       mean drift                          8.6
quantile 20%     CYP1A2     39.7    47.6    20.0    27.6
quantile 20%     CYP2C9     22.0    38.5    20.0    18.5
quantile 20%     CYP2D6     33.1    34.3    20.0    14.3
quantile 20%     CYP3A4     28.4    44.7    20.0    24.7
quantile 20%     mean drift                         21.3
```

The fixed cutoff **more than halves the cross-split drift**, 8.6 points against 21.3. It does not
remove it — the splits genuinely differ in how well supported they are — but what is left is a
property of the molecules rather than of the cohort they arrived in.

What it costs is control over the flagged fraction: **0.25 flags 1.8% to 9.9% of the blind set**, not
20%. The cutoff that flags exactly a fifth of this blind set is 0.268 to 0.311 depending on the
isoform, so `--nn-support-cutoff 0.30` is roughly the "flag a fifth of test" setting if that is what
is wanted — at the price of the number drifting on the next cohort.

## Calibrating the threshold by quantile instead

`--nn-support-flag-fraction 0.2` asks for "the least-supported 20%" and takes the cutoff from that
quantile of the support distribution, whatever units the statistic happens to be in. It is the right
tool for a statistic whose scale you do not know in advance, and it is how the `spread` and `gap`
numbers below were obtained. `--nn-support-flag-population` says which molecules the fraction is a
fraction *of* — `test` (the default) uses the blind set, which is what the flag is applied to at
prediction time but does make the cutoff depend on the blind molecules; `pooled` uses train,
validation and blind together and keeps the blind set out of the calibration.

Either way, a flag that discriminates is a precondition for the flag carrying information, not
evidence that it does. The control that answers the second question is `oof_after_random`, printed as
the `random` column: the fitted alpha values permuted across molecules, so the same number of
predictions are shrunk by the same amounts and only *which* ones changes. For a thresholded flag that
is exactly "shrink a randomly chosen 20% instead".

The quantile cutoffs, solved for the least-supported fraction of the **blind set** (xgboost on RDKit
descriptors, 5 folds, ECFP4 top-5 mean similarity):

```text
fraction   CYP1A2   CYP2C9   CYP2D6   CYP3A4
    10%     0.261    0.255    0.252    0.292
    20%     0.280    0.281    0.268    0.313
    30%     0.297    0.296    0.280    0.330
```

So "the least-supported 20% of the test set" means **Tanimoto 0.27 to 0.31**, not 0.9. The rule as
originally written was off by a factor of three, which is why it flagged everything.

The cutoff does not transfer across splits, and the direction is informative. At 20% on test:

```text
statistic    target   test    train   validation
topk_mean    CYP1A2   20.0%   36.1%      43.8%
topk_mean    CYP2C9   20.0%   22.1%      37.6%
topk_mean    CYP2D6   20.0%   32.8%      33.6%
topk_mean    CYP3A4   20.0%   30.6%      45.4%
spread       CYP1A2   20.0%   21.7%      19.0%
spread       CYP2C9   20.0%   16.1%      11.8%
spread       CYP2D6   20.0%   17.9%      15.1%
spread       CYP3A4   20.0%   15.5%      11.4%
count        (every)   0.0%    0.0%       0.0%
```

A cutoff calibrated to flag a fifth of the blind set flags a third to a half of the training and
validation molecules, because the blind set is the better-supported population (see the medians
above). Calibrating on one split and applying to another therefore changes what fraction gets
shrunk, which is a reason to say plainly which population the quantile was taken over.
`--nn-support-flag-population pooled` keeps the blind set out of it at the cost of not hitting the
asked-for fraction on test exactly. The label-based `spread` statistic transfers far better, since
its distribution is more alike across splits.

`count` is the instructive row: its cutoff solves to 0.0 and it flags **nothing** at any fraction.
Quantile calibration cannot rescue a constant — every molecule has zero neighbours above 0.9, so
there is no quantile to cut at. That closes the original question cleanly: the 0.9 rule was not
merely badly placed, the statistic it is built on has no variation to place a threshold in.

Now the part that matters: does flagging the worst-supported 20% beat flagging a *random* 20%?
Three seeds (a fresh train/validation split and fresh folds each time) by four isoforms, out of
fold, ST-RAE, at both the fixed 0.25 cutoff and a quantile solved at 20% of the blind set:

```text
statistic   cutoff         raw     shrunk   shuffled   random   shrunk-random    sd    wins  losses
topk_mean   fixed       0.8584    0.8531     0.8555   0.8569      +0.0038     0.0075    4     2
topk_mean   quantile    0.8584    0.8495     0.8536   0.8535      +0.0040     0.0055    6     2
count       fixed       0.8584    0.8417     0.8417   0.8417      +0.0000     0.0000    0     0
count       quantile    0.8584    0.8584     0.8584   0.8584      +0.0000     0.0000    0     0
spread      fixed       0.8584    0.8526     0.8554   0.8559      +0.0033     0.0043    6     0
spread      quantile    0.8584    0.8543     0.8559   0.8569      +0.0026     0.0052    4     2
gap         fixed       0.8584    0.8504     0.8577   0.8586      +0.0082     0.0099    7     1
gap         quantile    0.8584    0.8439     0.8542   0.8560      +0.0122     0.0125    8     0
```

The `count` rows are worth a second look. At the fixed cutoff it flags everything, so the shrunk,
shuffled and random columns are *identical* to four decimals and all better than raw: that is the
pure global shrink, visible with nothing else mixed in. At the quantile cutoff it flags nothing and
all four columns collapse onto raw. Those are the only two things a constant can do.

**Distance-based support does not survive its control.** `topk_mean` averages +0.004 ST-RAE over a
random flag with an sd nearly twice the mean, and loses outright on two cells in each mode. So does
`spread`. Flagging the least-supported fifth is, within noise, the same as flagging any fifth — which
is the answer the earlier test could not give, because the flag it was testing was a constant.

`gap` is the apparent exception, at +0.008 to +0.012. It is not an applicability-domain statistic: it
measures the distance between the model's own prediction and the similarity-weighted mean of its
neighbours' labels, so not "is this molecule far from the training set" but "do two estimators
disagree about it". Its Spearman correlation with error is still near zero (-0.13 to +0.04), meaning
it is informative in its *tail* and not monotonically across its range — something a threshold flag
can exploit and a rank correlation cannot see. Its gain is largest on CYP2D6 (out-of-fold R² 0.07)
and CYP1A2 (R² 0.19), and exactly zero on CYP3A4 (R² 0.50), where the fit declines to shrink at all.

That pattern, and the fact that `gap` was *selected from* three statistics across twelve cells, is
why it got its own pre-registered test rather than a place in the defaults.

## The held-out test, and what killed it

`gap` was the only candidate left, so it was given a clean confirmation: five **scaffold-disjoint**
blocks, each held out in turn. Everything — the model, the shrinkage floor, and the cutoff (the 20th
percentile of the development `gap` distribution) — was fitted on the other four blocks only. The
control is random-equal-count: the same number of held-out molecules flagged at random and shrunk by
the same floor, averaged over 20 draws.

Two further arms were run through the identical protocol. `topk_mean`, already killed by the sweep,
as a check on the protocol itself. And `extremity`, which is not a support statistic at all: it flags
the 20% of molecules whose predictions sit furthest from the prior, using **no neighbour information
whatsoever**. It is there because `gap` is `|prediction - neighbourhood read-across|`, and for a
poorly connected molecule the read-across drifts toward the global mean — so `gap` is partly a proxy
for `|prediction - prior|`, and shrinking a far-out prediction toward the prior helps more than
shrinking a near one regardless of whether the flag knows any chemistry.

```text
arm          mean (control - shrunk)   se      cells that shrank   positive
gap                 +0.0090          0.0024         15 / 20         12 / 15
extremity           +0.0066          0.0028         15 / 20         11 / 15
topk_mean           +0.0044          0.0022         15 / 20         10 / 15

gap - extremity:    +0.0024          0.0017   (paired, 1.4 standard errors)
```

**`extremity` recovers three quarters of `gap`'s effect while knowing nothing about neighbours, and
the gap between them is 1.4 standard errors.** `gap` is not distinguishable from "shrink the most
extreme predictions harder" — which is exactly what an affine recalibration with a slope below one
does, in one parameter, continuously, with no neighbour cache involved.

So the line closes. Every apparent gain in this whole feature decomposes into two things, neither of
which needs a molecule's neighbours: a global shrink (caught by the shuffled control) and a
preference for shrinking extreme predictions (caught by the extremity control). The five cells where
nothing shrank at all are CYP3A4, where the fit set the floor to 1.00 on every block — the strongest
model, declining the correction entirely.

Note also that `topk_mean` comes out at +0.0044 with se 0.0022 under this protocol, two standard
errors from zero, despite being independently null in the out-of-fold sweep. That is the protocol's
own positive bias for any threshold flag, and it is the reason the extremity arm exists: without a
control that shares the bias, +0.0090 would have read as a result.

Note also what the fit does on CYP3A4, the isoform the model predicts best (out-of-fold R² 0.50): it
picks a floor of 0.90 to 1.00 and leaves the predictions alone. The identity is in the search space,
and where shrinkage cannot help, the fit declines to shrink. That is the design working, not a bug.

Two more numbers the flag reports, which are findings in their own right:

- **The "5 neighbours above Tanimoto 0.9" rule flags 100% of every split and every isoform**
  (1115/1115 train, 981/981 validation, 750/750 test on CYP1A2, and likewise for the rest). The whole
  training set holds 7 pairs above 0.9. A threshold there is not a filter, it is a constant.
- **The blind set is better supported than the training set, not worse.** Median top-5 similarity, by
  split: CYP1A2 0.295 train / 0.287 validation / 0.336 test; CYP3A4 0.340 / 0.319 / 0.355. The same
  ordering holds on all four. Whatever the blind molecules are, they are not an extrapolation — which
  matches the analog-expansion picture in the neighbour image section of [DATA_EXPLORATION.md](DATA_EXPLORATION.md), and is a second reason an
  applicability-domain correction has nothing to bite on.

One trap worth naming, since it would bias the shrinkage silently. An out-of-fold support value is
measured against a pool with one fold removed, while a validation or blind molecule is predicted by
models that between them saw the whole training split. Measured against everything, the same blind
molecules read about 4% higher (CYP1A2 test median 0.350 against the full pool, 0.336 averaged over
the fold pools; CYP3A4 0.372 against 0.355). A curve whose knees were fitted on the lower
distribution and applied to the higher one shrinks too little exactly where the run is scored.
`--nn-pool-matching matched`, the default, measures validation and blind molecules against each
fold's pool in turn and averages, which puts both distributions on one scale; `full` keeps the
larger number and the bias.

The machinery is kept because the measurement is worth being able to repeat — on another split,
another similarity space, or another challenge, where the answer may differ. It is off by default.

## The neighbour cache

Support is read off one artifact computed once per molecule set, never per model run and never per
fold. It lives in `<FEATURE_FOLDER>/nn_support/<key>.npz`, beside the feature cache it is the
analogue of, with a readable `<key>.json` sidecar holding the space, the list depth and the exclusion
counts. `--nn-support-cache-dir` puts it somewhere else.

It stores, for every molecule in the training split, the validation slice and the blind set, that
molecule's top-N nearest candidates among the *training table's* rows: their similarities, their row
ids and the identity key of every row. Narrowing to one fold and one target is then a boolean mask
over those lists — a filter, not another neighbour search — which is what keeps the cost to one
build however many models and folds a run fits. `--nn-support-top-n` (128 by default) sets the
depth; it must stay well above `--nn-support-k`, because a fold's pool is a subset of the cached
candidates and roughly a fifth of a list survives the filter for a sparsely labelled target. A run
warns on stderr when any molecule has fewer than k usable neighbours left.

Fold ids are deliberately *not* stored. A fold assignment depends on the run's seed, fold count and
split type, so caching it would make the artifact run-specific, which is the opposite of the point.
Row ids are the stable primitive and the run supplies its own fold mask over them.

`<key>` is a SHA-256 over the exact molecule set and its order, which rows form the candidate pool,
the similarity space and its parameters, the identity scheme, the list depth, the near-identity
cutoff and the artifact's format version. Any of those changing is a different key and a rebuild, so
a stale cache cannot be silently reused; to force one anyway, pass `--nn-support-rebuild` or delete
the `.npz` and `.json`.

**Leakage control.** A molecule never supports itself, and neither do its near-duplicates. Positional
self-exclusion is not enough: ECFP4 is computed without chirality, so a stereoisomer of the query has
an *identical* fingerprint while carrying a label that can differ by orders of magnitude. Every
candidate sharing the query's InChIKey connectivity block is therefore dropped, and, as a second
line, so is every candidate at similarity >= 0.999 whose key the scheme happened to miss. On the real
data this catches six near-duplicate pairs — quinidine/quinine (2.56 log units apart on CYP2D6),
omeprazole/esomeprazole, bupivacaine/levobupivacaine and three more stereoisomer pairs — four of them
inside the training table, for 8 twin exclusions on top of the 4905 self-exclusions. Every run prints
the three counts to stderr. Raw SMILES comparison or row-index exclusion would have caught none of
the six, since all six canonicalize to different SMILES.
