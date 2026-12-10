# Splitting and evaluation

> **Keep this file in step with the code.** If you change how a run is scored or what a report holds,
> update it in the same pull request. [PIPELINE.md](PIPELINE.md) is the overview; the data reaches
> this stage from [PREPDATA.md](PREPDATA.md), which also covers how the folds are made.

## Cross-validation

`main.py` scores a model by 5-fold cross-validation (`--folds` to change it):
[`cv_folds`](PREPDATA.md#splitting) makes the folds, and `evaluate.cross_validate_model` fits a fresh
copy of the model on each fold's training rows and predicts its test rows, so every row gets one
out-of-fold prediction. The model saved to `models/` is then refit on **every** row; no metric scores
it directly — the cross-validation scores estimate how it does on new molecules. A run fits the model
`folds + 1` times, so it takes about six times as long as a single fit.

`cross_validate_model` also takes an optional `groups`, a label per row. It reaches only an estimator
whose `fit` asks for `groups` — a model that cross-validates internally, so its inner folds can hold
out whole chemical series — and leaves every other model's fit unchanged. `main.py` passes the
scaffolds from `prepare_data`.

The default split holds out whole chemical series by `Scaffold_ID`, which is what makes those scores
mean anything; `--split random` leaves repeats and close analogues on both sides of a fold and
flatters them. See [PREPDATA.md](PREPDATA.md#choosing-a-split).

## What a run writes

Everything lands in `reports/<run>/`, except the model itself. `generate_report` refuses to write
into a directory that already exists, so a run name is used once.

| File | Holds | Written |
|---|---|---|
| `metrics.csv` | each metric pooled over all out-of-fold predictions (`value`, which the plot shows), beside its mean and standard deviation over folds (`fold_mean`, `fold_std`) | always |
| `predictions.csv` | one row per measurement, worst first: `y_true`, `y_pred`, `fold_error` (the factor it is out by), `cv_fold`, `mahalanobis` / `relative_mahalanobis` and `tanimoto` / `relative_tanimoto` | always |
| `true_vs_predicted.png` | measured against out-of-fold predicted log10 Kp,uu | always |
| `run_details.json` | everything needed to reproduce and sanity-check the run: row / molecule / feature counts, the estimator and its hyperparameters, the CV scheme, pooled and training metrics, runtime, and the python / numpy / pandas / scikit-learn / rdkit versions | always |
| `error_vs_mahalanobis.png` | error against distance from the training data, on both the log10 and the fold scale | always |
| `error_vs_tanimoto.png` | error against distance to the nearest training molecule | data carries fingerprints |
| `error_vs_variance.png` | error against ensemble spread, on both the log10 and the fold scale | model has ensemble members |
| `williams.png`, `williams.csv` | out-of-fold leverage and standardized residual per row | linear model, non-degenerate |
| `models/<run>.joblib` | the model **refit on every row** — not the one any metric scored | always |

`run_details.json` also records why an optional output is missing, so a run can be checked without
opening a plot: `ensemble_note` when there is no spread to take, `williams` when the plot was refused,
and a `note` inside `mahalanobis` or `tanimoto` when that domain could not be measured.

**Ensemble spread.** When the model's members each predict on their own — bagging and random forests —
`predictions.csv` carries `ensemble_sd`, the standard deviation across members for that row. If it
tracks the error, it is a usable confidence measure and the worst rows can be held back for review;
`run_details.json` records the Spearman correlation. Boosting (xgboost, lightgbm) sums its trees, so
one tree is a correction rather than a prediction and there is no spread to take: `ensemble_note` says
so, and neither the column nor the plot is written.

## Applicability domain: Mahalanobis distance (`src/evaluate.py`)

The one applicability domain every model gets. For each fold, `held_out_mahalanobis` measures how far
each held-out row sits from the **training rows' centroid**, in the feature space the estimator
actually sees (after the pipeline's scaling and imputation — `preprocessed`). `predictions.csv` gets
two columns: `mahalanobis`, the distance, and `relative_mahalanobis`, that distance over the fold's
cut-off, so rows from folds with different cut-offs share one line at 1. Past 1 is outside the domain.

- **The covariance is Ledoit–Wolf shrunk**, not the sample covariance. A run can have more features
  than training rows, and the sample covariance is singular whenever it does, which leaves the
  textbook distance undefined. The shrinkage intensity is estimated from the data, so there is no
  parameter to pick.
- **The cut-off is the 95th percentile of the fold's own training distances** (`MAHALANOBIS_PERCENTILE`),
  not a chi-square quantile: molecular descriptors are nowhere near multivariate normal, and this is
  how h\* is read off the training rows too.
- **It asks nothing of the estimator**, only of the preprocessing in front of it, so unlike the
  Williams plot it works for random forests, boosting and the GP — the models that otherwise have no
  applicability domain at all. On a linear model the two agree closely (Spearman 0.83 between
  `relative_leverage` and `relative_mahalanobis` for ridge on the default blocks), which is the check
  to repeat if the code changes.
- There is no domain, and a `UserWarning` gives the reason, only when the training rows carry no
  spread at all — every feature constant, so the cut-off would be 0 and 0/0 would put every row both
  inside and outside. The columns are then left out entirely rather than filled with nonsense.

**Read the Spearman correlation before acting on the flags.** `run_details.json`'s `mahalanobis` block
records each fold's `cut_off`, `n_outside_domain`, and `spearman_distance_vs_abs_error` — directly
comparable with `ensemble.spearman_sd_vs_abs_error` on the same run. On the default public run that
correlation is **0.06 for ridge and 0.07 for the random forest**: the distance flags 197 of 435 rows
as outside the domain but barely orders them by error (RMSE 0.53 inside against 0.62 outside). Two
reasons, both worth knowing before quoting the flag count:

- With ~200 features the distances concentrate — the median held-out row sits at 0.97 of the cut-off —
  so a 95th-percentile line slices straight through the bulk of the distribution and the 45% flag rate
  says more about that concentration than about any one molecule.
- Under the scaffold split a held-out row's whole chemical series is absent from its fold's training
  rows, so a high flag rate is expected and is not by itself a sign the model is unfit.

So treat it as a description of the data, not yet as a usable confidence measure. It is the floor an
alternative has to beat, and the features it is computed on are the suspect engineered ones.

## Applicability domain: Tanimoto distance (`src/evaluate.py`)

The structural domain, and the only one that does not look at the engineered descriptor columns.
`held_out_tanimoto` gives each held-out row `1 - its highest Tanimoto similarity to any training
molecule`, so 0 means a structural twin was in training and 1 means it shares no fingerprint bit with
anything the model saw. `predictions.csv` gets `tanimoto` and `relative_tanimoto` (the distance over
the fold's cut-off).

- **The fingerprint is `FINGERPRINT_BLOCK` (`ecfp4`), taken from the cleaned data before
  `select_blocks`.** `prepare_data` returns it as a fifth value for exactly this reason: a default run
  models `physchem pka conditions` and no fingerprint at all, and a domain describing the chemistry
  must not change when `--blocks` does.
- **The cut-off is the 95th percentile of the fold's training distances** (`TANIMOTO_PERCENTILE`),
  **leave-one-out** — a training molecule's nearest neighbour is itself, which would put every
  training distance at 0 and collapse the cut-off.
- **Whether it is available is read off the data, never the dataset name** - and that distinction
  turns out to matter rather than being a formality. A dataset with no fingerprint columns gets a
  `UserWarning` and a note instead of invented columns. The internal data has no `SMILES` column, so
  it is tempting to assume it can have no structural domain; it carries a precomputed fingerprint
  block all the same, and does get one. Keying this off the dataset name would have silently thrown
  that away. All three of `--dataset public|internal|combined` produce the plot.

**It is the weakest of the three measures on the data we have.** For ridge on the public data it
correlates **0.02** with absolute error (p = 0.62) against 0.06 for the Mahalanobis distance and 0.11
for leverage, and its furthest and nearest deciles differ by 0.59 against 0.54 RMSE — effectively
flat. It is reported for every run so that can be checked on other models and datasets rather than
assumed, but do not hold rows back on it today. Two numbers worth reading beside it: no held-out row
has a near-identical training molecule (the scaffold split is working, so this is not leakage), and it
correlates 0.54 with the Mahalanobis distance, so it is measuring something real — just not something
that predicts this model's error.

## Williams plot (`src/evaluate.py`)

For linear models (any `sklearn.linear_model` estimator, or a bagged ensemble of them),
`cross_validate_model` also gathers an **out-of-fold** Williams plot, and the report adds
`williams.png` and `williams.csv`. For each fold, `williams_analysis` takes the model fit on that
fold's training rows and computes the leverage and standardized residual of its held-out rows, so every
row appears once, measured against the model that predicted it, like the out-of-fold predictions. The
saved model, refit on every row, has no Williams plot of its own.

- Leverage uses the ridge hat matrix on the preprocessed features with the estimator's `alpha`, because
  there are more features than training rows. Each fold's cut-off is h\* = 3·df/n for that fold's model,
  where df = trace(H). The plot shows leverage / h\*, so every fold's cut-off is 1 (folds have similar n,
  so their h\* differ little; `run_details.json` lists them). The response-outlier limit is ±3
  standardized residuals.
- There is no plot, and a `UserWarning` gives the reason (also saved to `run_details.json`), when the
  model is non-linear (random forest, xgboost, ...), when any fold's input matrix is degenerate —
  unregularized (alpha = 0) with rank below the feature count, as with the default `bagged_linear` —
  or when the estimator's penalty is not the L2 one the hat matrix assumes (`L2_PENALTIES`).
- **The penalty has to match the hat matrix.** Leverage here is
  `H = Xc (XcᵀXc + alphaI)⁻¹ Xcᵀ`, which is the ridge estimator written out, so `alpha` must be an
  L2 penalty. Lasso's `alpha` scales `|beta|` instead, and feeding it to this formula barely shrinks
  anything: on the public data lasso at `alpha=0.01` reported ~236 effective parameters against the
  69 coefficients it actually keeps, pushing h\* to 1.5 and flagging 580 of 582 rows. That plot
  described a model that was never fitted, so `williams_analysis` now refuses it.
- **Many features make it meaningless.** A training row's leverage is at most 1 (H is a projection), but
  h\* = 3·df/n passes 1 once df > n/3, and with ridge df grows with the number of features. The cut-off
  then lies beyond all of the training data; `cross_validate_model` warns and `run_details.json` records
  the note. On the public data, ridge with every block (3,161 features) gives h\* ≈ 1.7 per fold; on the
  continuous `physchem` block alone (`--blocks physchem`), h\* ≈ 0.8. Held-out rows can have leverage above
  1: for a row outside the training data x(XᵀX)⁻¹xᵀ has no upper bound.
- Under the scaffold split a held-out row's whole chemical series is missing from its fold's training
  rows, so many rows fall outside the domain (247 of 582 for ridge on `physchem`). Under `--split random`,
  repeats of a molecule in the training rows have identical features, so they look in-domain.

## Best subset selection

`sparse_regression` fits least squares with a ridge term and **at most `k` non-zero coefficients**
(`--param k=...`, default 5), so the sparsity is a stated choice rather than a side effect of a
penalty. `sparse_regression_cv` picks `k` by cross-validation inside each fit, splitting on the
chemical series `prepare_data` hands it, so its inner folds hold out what the outer folds do. Both
need Gurobi (`environment.yml`); the estimator is `src/sparse_regression.py`.

It follows 15.095 Lecture 3: a first-order hard-thresholding pass plus a one-swap local search finds
a good support, then a cutting-plane master problem over the support tries to prove no other
`k`-subset fits better.

- **At the default feature width it does not finish that proof, and you should not read it as if it
  had.** Measured on fold 0 of a default public run (368 training rows, 195 features, `k=10`): the
  master's lower bound never rises above `c(1)`, the full-support ridge value, so the gap sits at
  ~30% however long it runs. Budgets of 1, 5, 15 and 60 Gurobi work units returned the *same* subset,
  objective and gap, taking 1.7s to 177s. A direct big-M or indicator MIQP over the coefficients
  stalls at the same gap, so this is the problem at this size, not the formulation. What the model
  returns is the first-order plus local-search solution, which branch-and-bound never improved on.
  That is why `work_limit` defaults to 2 rather than something generous: a bigger budget buys time,
  not a better answer. Raise it (`--param work_limit=60`) on a narrower feature set, where it pays.
- The certificate is real where the problem is small enough: `k=2` at the same width proved
  optimality in 6s, and narrower feature sets finish before any budget binds. `run_details.json`
  records `selection.solver.status` and `mip_gap`, so every run says which case it was.
- This is the regime the lecture itself flags: the dual method needs many samples, and its published
  timings use n in the tens of thousands against our 368.
- **No Williams plot and no SHAP chart.** `is_linear` recognizes only `sklearn.linear_model`
  estimators, so the run records a note instead. The note calls the model non-linear, which is
  inaccurate - it is exactly linear in the preprocessed features, and `coef_`/`intercept_` are
  exposed - but widening that gate was deliberately left for a separate change.

## What to watch for when modelling

- **Only the scaffold split keeps repeats apart.** 126 structures appear on more than one row. The
  default scaffold split holds every repeat of a molecule out together; `--split random` does not,
  so the same molecule lands on both sides of a fold and flatters the scores. Results from before
  cross-validation (a row-wise train/test split, where 58 of 117 test rows shared a SMILES with a
  training row) are not comparable. `split_columns` returns `groups` (SMILES) to identify repeats.
- **Public and internal results are not comparable.** The data come from different sources and
  protocols, and a model trained on one transfers poorly to the other. A combined
  run is not comparable with either, since it models fewer features than either dataset holds on its
  own — see [LOADDATA.md](LOADDATA.md#the-combined-dataset).
- **The public basic pKa look too low**, so the `pka` block understates how protonated bases are. See
  [LOADDATA.md](LOADDATA.md#pka).
- **Rows sharing a structure have identical features but can have different targets.** That
  spread is irreducible error, not a bug. Only 2 of the 582 merged rows show two papers agreeing
  exactly, so the error floor here is not small.
- **The effective sample size is 342 molecules, not 582 rows.**
- **`Drug name` is not unique** — 417 distinct names across 582 rows. Identify molecules by SMILES.
- **Never align these rows by `Drug name`.** It is not a key, so `.loc[...]`/`reindex` against it
  multiplies rows instead of reordering them. `prediction_table` pairs measurements with predictions
  by position.
