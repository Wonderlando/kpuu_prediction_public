# Onboarding: kpuu_prediction

We predict Kp,uu (the unbound brain-to-plasma partition coefficient) from molecular features.
This file gets you running. `CLAUDE.md` has the project notes and [PIPELINE.md](PIPELINE.md) the data
flow, with [LOADDATA.md](LOADDATA.md), [PREPDATA.md](PREPDATA.md) and
[EVALUATION.md](EVALUATION.md) behind it — read them once you're set up.

## 1. Get the code

```bash
git clone https://github.com/Wonderlando/kpuu_prediction.git
cd kpuu_prediction
```

Ask Lan to add you as a collaborator so you can push.

## 2. Create the environment

```bash
conda env create -f environment.yml
conda activate kpuu
```

Re-run with `conda env update -f environment.yml` when `environment.yml` changes. It sets
`PYTHONNOUSERSITE=1`, so pip packages outside conda can't shadow the pinned versions.

## 3. Get the data (not in git)

`data/` is gitignored — get a copy from a teammate. You need the six per-paper CSVs in
`data/partitioned/` (**read-only**: code must never write there) and
`data/additions/pka_predictions.xlsx`. Then build the merged dataset, the only file the pipeline
writes under `data/`:

```bash
python main.py --build-data
```

The internal data is confidential and lives in a Dropbox app folder, not in `data/`. To use it, get
`DROPBOX_APP_KEY`, `DROPBOX_APP_SECRET` and `DROPBOX_REFRESH_TOKEN` from a teammate and put them in a
`.env` at the repo root (gitignored, never commit it). The public data needs none of this.

## 4. Check that it runs

```bash
python main.py --model ridge --run-name smoke_test
```

```
smoke_test: ridge on public data, 483 rows (326 distinct SMILES) x 198 features from physchem pka conditions, 5-fold scaffold CV
rmse            0.567
mae             0.451
r2              0.324
within_2fold    0.391
within_3fold    0.611
Saved report to reports/smoke_test/ and model to models/smoke_test.joblib
```

If your numbers match, your environment and data are identical to ours (all seeds are fixed to 0).
Expect three warnings as well: one naming the columns used as measurement conditions (`assay_method`),
one saying 43 rows were dropped for having Kp,uu >= 3, and one saying 95 rows that repeat a
measurement were averaged into 39. The cap is the default; `--keep-high-kpuu` turns it off and keeps
those rows. The averaging is not optional: rows alike in everything but their Kp,uu and their name
become one row at the geometric mean of their Kp,uu. Do not read a lower r2 than an older report as a
regression: both steps shrink the target variance, so r2 falls while rmse barely moves. Compare on
rmse or within_2fold, never on r2 — and note that any report written before the averaging landed is
over 539 rows, not these 483.

The Williams plot's cut-off h* is about 0.17 per fold here: `alpha=1000` and the default blocks leave
the effective degrees of freedom near 22 against ~386 training rows, so h* = 3*df/n stays well below 1
and the applicability domain means something (11 of 483 rows fall outside it).

Scores are modest by design: they are out-of-fold under the scaffold split, which holds out whole
chemical series, so they estimate how the model does on a genuinely new series rather than on
analogues of what it has already seen. A random split scores far higher and means far less. `python main.py --help` lists the options:
`--dataset public|internal|combined`, `--blocks` (feature blocks), `--features` (a named set of
columns within them), `--model`, `--param`,
`--split scaffold|random`, `--folds` and more.

That run writes its plots, metrics and out-of-fold predictions to `reports/<run name>/`; open
those to see what the pipeline produced.

## 5. Where things live

| Path | What |
|---|---|
| `src/columns.py` | what the columns are called and which feature block each belongs to |
| `src/merge_sources.py` | merges the per-paper files into `data/merged_sources.csv` |
| `src/load_internal.py` | downloads the internal data from Dropbox |
| `src/combine_datasets.py` | stacks the public and internal data (`--dataset combined`) |
| `src/prep_data.py` | load, clean, X / y / groups, CV folds; `prepare_data` runs them all |
| `src/features.py` | the feature step: ionization, conditions, feature blocks, scaffolds |
| `src/models.py` | models (add a builder, register it in `MODELS`) |
| `src/sparse_regression.py` | best-subset linear regression solved with Gurobi |
| `src/evaluate.py` | cross-validation, metrics and reports |
| `src/plots.py` | plots |
| `reports/<run>/`, `models/<run>.joblib` | run outputs (gitignored) |

Reusable code goes in `src/`. The exploratory notebooks and the `research/` notes were **removed
for confidentiality** - they held saved outputs computed from the internal dataset. Use `main.py`
to run the pipeline; if you write a notebook locally, keep it out of version control unless every
output is cleared.

## 6. Things that will bite you

`CLAUDE.md` lists all the known problems. The ones that catch people first:

- **The features are suspect.** Someone else pooled and engineered them. Validate before you trust a result.
- **Not every row measures the same thing.** Microdialysis and homogenate Kp,uu differ up to 100-fold
  for one molecule, so the default run gives the model `assay_method` as a feature.
- **The same molecule can still appear on several rows.** Rows identical but for their Kp,uu are
  averaged into one, but a molecule measured by two methods keeps a row for each. The default scaffold
  split holds every repeat and its analogues in one fold; `--split random` does not, which flatters
  the scores.
- **Dataset and chemistry are confounded.** Each paper has its own chemotypes, so a good score can just
  mean the model learned which paper a molecule came from.
- **The internal data is confidential.** Runs on it write its IDs and values to `reports/` and `models/`
  (gitignored): never share or commit them, and clear notebook outputs before committing. This is
  why `notebooks/` and `research/` are not in the repository.

## 7. If you use Claude Code

`CLAUDE.md` and `.claude/settings.json` load automatically, and the settings block edits to `data/`.
Ask it to "explain the pipeline in main.py" for a guided tour.
