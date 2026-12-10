# kpuu_prediction

Predict Kp,uu (unbound brain-to-plasma partition coefficient) from molecular features.

The features we were given are suspect. They were pooled from several sources and then
feature-engineered by someone else, so validate features before trusting them and say so when
a result might be an artifact of the features rather than real chemistry.

## Layout

- `src/columns.py`: what the columns are called and which feature block each belongs to
  (`FEATURE_BLOCKS`, `block_of`, `normalize_columns`). Imports nothing from the project, so the rest
  imports one way: columns -> features / combine_datasets / merge_sources -> prep_data -> main
  (`main.py` also reads the blocks from it directly)
- `src/merge_sources.py`: combines the per-paper files into `data/merged_sources.csv`
- `src/load_internal.py`: downloads the internal data from Dropbox, as the file has it, with its pKa and
  scaffolds joined on
- `src/prep_data.py`: the same steps for every dataset - loading (`load_data`), preprocessing
  (`clean_data`, which starts by giving every dataset one spelling per column -
  `columns.normalize_columns` - and drops the rows at or above `KPUU_CAP` unless told otherwise),
  X / y / groups (`split_columns`), cross-validation folds (`cv_folds`); `prepare_data`
  runs them all, with the feature step between cleaning and splitting
- `src/combine_datasets.py`: stacks the public and internal datasets into one
  (`build_combined_dataset`), the upstream step `load_data` runs for `--dataset combined`
- `src/features.py`: the feature step (`build_features`) - pKa as fraction ionized (`add_ionization`),
  measurement conditions such as `assay_method` as features (`add_conditions`), feature-block selection
  (`select_blocks`), squared and assay-method interaction terms on the continuous features
  (`add_expansions`, chosen with `--terms`), scaffolds (`add_scaffolds`). Row-wise only: anything
  fitted to the data goes in the model pipeline
- `src/models.py`: models, including the two that scikit-learn does not provide - `GPyRegressor`
  (GPy Gaussian process, RBF + Linear kernel) and `DiffusionMapRegressor` (diffusion-map embedding
  with a ridge head) - and `with_pca`, the optional PCA step of the model pipeline
- `src/sparse_regression.py`: the best-subset estimators `models.py` registers as `sparse_regression`
  and `sparse_regression_cv`, solved with Gurobi. Imports nothing from the project; `models.py` imports it
- `src/evaluate.py`: metrics, diagnostics, reports
- `src/plots.py`: plots
- `notebooks/` and `research/`: **removed for confidentiality.** The exploratory notebooks and the
  research working notes carried saved outputs computed from the confidential internal dataset, so
  they are not part of this repository. Nothing the pipeline needs was lost: reusable logic already
  lived in `src/`, and `main.py` runs every stage. Write new notebooks locally if you want them, but
  keep them out of version control unless every output is cleared.
- `docs/PIPELINE.md`: diagram and short description of how data flows from the raw CSVs to a fitted
  model, with one stage document behind it: `docs/LOADDATA.md` (merge, internal data, combined
  dataset), `docs/PREPDATA.md` (cleaning, the feature step and the feature blocks, the split) and
  `docs/EVALUATION.md` (cross-validation, the Williams plot, modelling caveats).
  **Update the overview and the relevant stage document in the same PR whenever the pipeline changes.**
- `tests/`: unit tests; shared synthetic fixtures in `tests/conftest.py`
- `models/`: serialized fitted models (gitignored)
- `reports/`: tables, plots and other visualizations for given runs (gitignored)

Reusable logic belongs in `src/`; notebooks should import it rather than redefine it.

`main.py` runs the whole pipeline (`python main.py --help` for options): `--dataset
public|internal|combined` picks the data (combined stacks the two on the features they share), `--blocks`
the feature blocks and `--features` a named handful of columns within them (`minimal`; pass
`--param alpha=10` with ridge, see `docs/PREPDATA.md`), `--keep-high-kpuu` keeps the rows the default drops (Kp,uu >= `KPUU_CAP`),
`--rebuild-data` re-runs the merge before training, `--split scaffold|random` and `--folds` the
cross-validation (5-fold, by Bemis-Murcko scaffold, by default). Each run writes plots,
metrics, out-of-fold predictions, out-of-fold feature importance by three measures (permutation in
`feature_importance.png` and `.csv`, and the same permutation over groups of correlated features in
`grouped_importance.png` and `.csv`, whose `members` column names the columns in each group, unless the run has more features than `MAX_IMPORTANCE_FEATURES`;
mean |SHAP| in `shap_importance.png` and `.csv`, unless SHAP cannot explain the model, which warns),
`error_vs_mahalanobis.png` and `error_vs_tanimoto.png` (the applicability domains, written for every
model; the Tanimoto one needs the data to carry fingerprints), an out-of-fold Williams
plot for linear models, `error_vs_variance.png` when the model has ensemble members, and `run_details.json` to
`reports/<run name>/` and the model (refit on every row) to `models/<run name>.joblib`. To add a model, write a builder in `src/models.py` and register it in `MODELS`.

## Data

Everything under `data/` is gitignored, so each group member keeps their own local copy there.

**`data/partitioned/` is read-only** — it holds the primary per-paper data and code must never
write to it. The rest of `data/` may be written to, but only by the merge pipeline
(`src/merge_sources.write_merged_dataset`). Loading and cleaning functions still return
DataFrames rather than saving them, and run outputs go to `models/` or `reports/`.

- `data/partitioned/*.csv`: **the raw data.** One file per source paper (Chen, Giang, Gulave,
  Kosugi, Lawrenz, Morales), 584 rows in total. Identifier columns are `Drug`, `SMILES`,
  `SMILES_std`. Nothing in the repo writes these — treat them as the fixed starting point and read
  them as-is.
- `data/additions/pka_predictions.xlsx`: predicted pKa (`pKa_Acidic`, `pKa_Basic`), one sheet per
  paper listing the same drugs in the same order as its CSV. The merge joins it by position (see the
  pKa section of `docs/LOADDATA.md`); it is the only Excel file the pipeline reads, and nothing writes it.
- `data/merged_sources.csv`: the six sources combined by `src/merge_sources.py`. 582 rows x 14,661
  columns over 342 distinct structures: `Drug name`, `Kpuu observed`, `SMILES`, then `assay_method`
  and `sources`, then every feature column the per-paper files carry, then the two pKa. The merge
  selects no features and adds nothing computed from the target; which feature blocks a model uses is chosen downstream
  by `select_blocks` (`FEATURE_BLOCKS`, `DEFAULT_BLOCKS` in `src/columns.py`). Rebuild it with
  `python main.py --build-data`, or `--rebuild-data` to rebuild and then train.
- **The internal data** is confidential and lives in a Dropbox app folder, not in `data/`.
  `src/load_internal.py` downloads it into memory as it is, joining its pKa file
  (`drugs_kpuu_pka.csv`) and the `Scaffold_ID` of its scaffold file
  (`drugs_kpuu_scaffolds_anonymized.csv`) on `Drug_ID` (it needs `DROPBOX_APP_KEY`,
  `DROPBOX_APP_SECRET` and `DROPBOX_REFRESH_TOKEN` in the environment or `.env`); never save it
  under `data/`. `clean_data` renames its `Drug_ID` / `Kpuu_observed` / pKa columns; its condition
  columns fit no feature block, so `features.add_conditions` turns them into features (the `conditions`
  block) without naming them. Keep it that way: pipeline code (`src/`, `main.py`, `tests/`) never drops,
  filters or encodes a column only the internal data has by its name; use rules derived from the data
  (constant, fits no block). The only internal names there are the ones needed to read it - `RENAME`,
  `src/load_internal.py`, and the internal spellings among the `FEATURE_BLOCKS` prefixes,
  `PREFIX_ALIASES` and `NAME_ALIASES`. `src/combine_datasets.py` asserts one *fact* about the internal data rather than
  naming any of its columns: that every internal measurement is brain homogenate
  (`INTERNAL_ASSAY_METHOD`), which is what gives the two datasets one shared `assay_method` column to
  stack on - delete it if a later file mixes methods and brings its own column.
  The internal data has no structures, so `UNIQUE_ID` groups it by its own ID (one group per row);
  `Scaffold_ID` is kept alongside, never as a feature, for the scaffold split to group by chemical
  series (the public data gets its own from `features.add_scaffolds`). Runs on it write
  confidential IDs and values to `reports/` and `models/`.
  Committed files - code, tests, docs - may name the internal dataset and its columns but must not
  reveal anything about its contents (molecule types, values, counts); tests use synthetic data.
- `data/data_public_features.csv`: the *original* merged dataset supplied to us. **Superseded —
  do not use it.** Its quality is poor: 57 rows have a target converted with `exp()` instead of
  `10**x`, and two rows carry the wrong compound's structure. Kept only so old runs remain
  reproducible.

### How the merge works

The merge keeps **one row per measurement** and prefers no method. Only exact duplicates are
dropped — same structure, same Kp,uu, same assay method — because a second copy of an identical
measurement adds nothing.

Averaging happens afterwards, in the pipeline rather than the merge: `prep_data.average_replicates`
collapses rows that agree on everything but their Kp,uu and the drug's name into one row holding the
**geometric mean** of their Kp,uu, which is the arithmetic mean of the log10 Kp,uu a model is fitted
to. `assay_method` is part of that key, so a molecule measured by two methods keeps a row for each.
It runs inside `clean_data`, after the cap, so `--keep-high-kpuu` changes which rows exist before any
of them is averaged. `docs/PREPDATA.md` has the row counts and the cases where this merges more than it
should.

Each row records `assay_method`, which matters because the sources do not measure the same
physical quantity: microdialysis samples unbound drug in brain extracellular fluid (Kp,uu,BBB),
while homogenate methods report whole-brain unbound concentration (Kp,uu,brain). For the same
molecule the two can differ 100-fold or more — imipramine is 0.015 by microdialysis and about 3.5
by homogenate. Condition on `assay_method` (the default run does: `features.add_conditions` one-hot
encodes it into the `conditions` block), stratify by it, or filter to one method; do not
assume the rows are comparable.

Source-to-method assignments live in `SOURCE_ASSAY`. A source not listed there is labelled
`mixed_or_unknown` with a warning, so a new dataset can be added without code changes.

The data will change: new versions of the internal file and more sources may follow. Don't
hard-code row counts, dataset names or column lists in `src/`. Derive them from the data, so a new
source can be added without code changes.

Known problems:
- **Mixed target scales.** Chen and Giang report `logkpuu` (log10); the others report `kpuu`.
  Convert to one scale before combining. Model log10 Kp,uu, since raw Kp,uu is strongly right-skewed.
- **Byte-order mark.** Read the CSVs with `encoding='utf-8-sig'`.
- **Repeated molecules are deliberate.** 342 unique molecules across the 582 rows of
  `merged_sources.csv`; 126 structures appear on more than one row because they were measured more
  than once. Rows sharing a structure have **identical features but can have different targets**.
  `clean_data` averages the repeats that also share an assay method, so what reaches a model is one
  row per structure *per method*; the disagreement still left between those rows is between methods,
  is real measurement spread rather than an error, and sets a floor on achievable error.
  `main.py`'s default scaffold split keeps every repeat of a molecule, and its close analogues, in one
  fold; `--split random` does not, so the same compound lands on both sides and flatters the scores.
  Runs from before cross-validation used a row-wise train/test split that leaked this way (58 of 117
  test rows shared a SMILES with a training row) and are not comparable. `groups` from
  `split_columns` (or `SMILES_std` in the partitioned files) identifies repeats; note the folds
  themselves are grouped on `Scaffold_ID`, which is coarser.
- **Drug names are not unique.** 417 distinct names across 582 rows, so the `Drug name` index that
  `split_columns` sets is not a unique key. Use `SMILES` to identify a molecule.
- **Two structures are wrong at source, and repaired on the way in.** In `Morales_et_al.csv`,
  "Mesoridazine" carries methotrexate's structure and "Selegiline" carries sertraline's. Giang has
  both correct, so `merge_sources.repair_mislabelled` copies the right structure, and every column
  computed from it, onto those rows before the sources are stacked; it checks the fault is still
  there first and warns if a source has been corrected upstream. `merged_sources.csv` is therefore
  right about them, but any report or partitioned file written before the repair is not.
- **One descriptor is excluded from every block.** RDKit's `Ipc` spans a five-million-fold range
  on the public data and gives the heaviest molecule a leverage thousands of times h\*. With it,
  ridge, lasso and the Gaussian process all score worse than predicting the mean; dropping it
  returns all three to their usual range, while random forest does not move either way, which is
  the tell. (Measured on the internal data, where the effect is sharpest; the figures are
  confidential and deliberately not recorded here.) `columns.EXCLUDED_FEATURES` drops it; `AvgIpc` carries the
  same quantity safely and stays. Don't re-add it without rerunning the Williams plots.
- **Never align rows by `Drug name`.** It is not a key, so `.loc`/`reindex` against it multiplies
  rows instead of reordering them. Align by position, as `src/evaluate.prediction_table` does.
- **Unusable columns.** 3,553 of the 14,656 feature columns in `merged_sources.csv` are constant or
  empty (the whole PubChem and xtb blocks among them) and carry no information; `clean_data` drops
  them, leaving 11,103 (the two pKa among them, which the feature step turns into fractions ionized). Of those, only one row has any
  missing value (Naltrexone, in the 3D holistic block) - which is outside `DEFAULT_BLOCKS`, so a
  default run has nothing to impute at all.
- **The public basic pKa look too low.** None is above 8.62, though many CNS drugs are amines with
  pKa 9–10.5 (propranolol: predicted 7.93, literature ~9.5), so the `pka` block understates how
  protonated bases are. The acidic values look right. Treat effects of the `pka` block with care.
- **Dataset effects.** Chemotypes cluster by source paper (e.g. Giang's dianilinopyrimidine series,
  Lawrenz's anilinoquinazolines), so dataset and chemistry are confounded.

## Conventions

- Use pandas and scikit-learn for data handling and modeling. matplotlib, scipy, statsmodels,
  umap-learn, xgboost, lightgbm, shap and rdkit are also allowed, dropbox and python-dotenv for loading
  the internal data, openpyxl for the pKa workbook, and gurobi for the sparse_regression models only.
  Ask before adding any other dependency, and add any new one
  to `environment.yml` (set up with `conda env create -f environment.yml`, then `conda activate kpuu`).
- Fix every random seed to 0 (`random_state=0`, `np.random.default_rng(0)`) so results are
  consistent across the project.
- Clear all Jupyter Notebook outputs before you commit. Outputs from a run on the internal data are
  confidential: that is why `notebooks/` was removed, so treat any new notebook as uncommittable
  until its outputs are cleared.

## Rules
- Never read, print, or edit `.env*` files.
- Never edit anything in the data folder.
- Never hardcode API keys, tokens, or passwords. Use env vars via `config.ts`.
- Never run destructive commands (`rm -rf`, `DROP`, `TRUNCATE`, migrations
  against non-local DBs) without asking first.
  - Never commit to `main`. Work on a branch named `<yourname>/<feature>`.
- Never push, force-push, or rebase shared branches. Humans push.
- Keep changes small and focused on the request. Don't refactor
  unrelated code or rename files unless asked.
- If a task needs more than ~5 files changed, stop and propose a plan first.
- Write or update tests for any behavior you change.
- If tests fail, fix the code — never delete, skip, or weaken tests to pass.