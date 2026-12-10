# Data pipeline

> **Keep these files in step with the code.** If you change how data is loaded, merged, cleaned,
> featurized or split, update this overview *and* the stage document below in the same pull request.

This document is just an overview, so for more details on each step click on the link to the appropriate markdown: 

| Document | Covers | Code |
|---|---|---|
| [LOADDATA.md](LOADDATA.md) | the merge, the internal data, the combined dataset, pKa sources, assay methods | `merge_sources.py`, `load_internal.py`, `combine_datasets.py`, `prep_data.load_data` |
| [PREPDATA.md](PREPDATA.md) | cleaning, the Kp,uu cap, the feature step, feature blocks, the split and the CV folds | `prep_data.prepare_data`, `features.py`, `columns.py` |
| [EVALUATION.md](EVALUATION.md) | cross-validation, what a run writes, the Williams plot, what to watch for | `evaluate.py` |

## Overview

```mermaid
flowchart TD
    A[("data/partitioned/ + data/additions/<br/>per-paper CSVs · predicted pKa · read-only")]
    E[("Dropbox app folder<br/>internal data · confidential")]

    L["load data<br/><i>merge · load public / internal · combine<br/>--dataset picks which</i>"]
    P["prep_data<br/><i>clean · build features · X / y / groups · CV folds · fingerprints</i>"]
    M["build model"]
    V["evaluate model<br/><i>cross-validate, then refit on every row</i>"]
    R["generate report"]
    O[("reports/&lt;run&gt;/ + models/&lt;run&gt;.joblib")]

    A --> L
    E --> L
    L --> P --> M --> V --> R --> O
```

## The stages

**load data** — `merge_sources.py`, `prep_data.load_data`, `load_internal.py`, `combine_datasets.py`
→ [LOADDATA.md](LOADDATA.md). Handles all the data loading for public and private. Merges public data and standardizes column names and scales. Also adds in pKa values and drops exact duplicates.

**prep_data** — `prep_data.prepare_data` → [PREPDATA.md](PREPDATA.md). Preps data for use in pipeline. Cleans data, builds features, and splits data (by default using scaffold splitting). `--blocks` chooses which feature blocks to keep and `--features` cuts those down to a named set of
columns (see [named feature sets](PREPDATA.md#named-feature-sets-select_named), which notes that
`--features minimal` needs `--param alpha=10` to match the result it was chosen against). It also sets the
fingerprint block aside before block selection, so the Tanimoto applicability domain in the evaluate
stage does not depend on which blocks a run models.  

**build model** — `src/models.py`. `--model` picks a builder from `MODELS`, which wraps the estimator
in a pipeline that standardizes the continuous descriptors, KNN-imputes what is missing and passes
the 0/1 columns through untouched. To add a model, write a builder here and register it in `MODELS`.

**Heavy-tailed descriptors are excluded upstream, not rescaled here.** `physchem_Ipc` reaches 10**12
where every other descriptor stops around 10**3: standardizing it left every ordinary molecule in the
same place, and the linear models answered with enormous coefficients (ridge scored worse than
predicting the mean). `Ipc` is in `columns.EXCLUDED_FEATURES`, so
`select_blocks` removes it from whatever block is asked for and no model ever sees it (see
[the feature blocks](PREPDATA.md#feature-blocks-select_blocks)).

That is the single convention. The pipeline used to carry a `CompressHeavyTails` transformer that
log1p'd any column above a 10**6 threshold, chosen by the size of its values rather than by name;
it was removed because it had stopped doing anything. `physchem_Ipc` was the only column above that
threshold on either dataset, across all ~10,000 feature columns, so with `Ipc` excluded it
transformed nothing, and dropping the descriptor against compressing it scored the same to within
the fold-seed noise (ridge 0.0000, random forest 0.0006). Two mechanisms for one column, only one of
them live, is worse than one.

**If a new descriptor ever behaves this way, add it to `EXCLUDED_FEATURES`** rather than
reintroducing a transformer. The symptom to watch for is a linear model whose R2 goes sharply
negative while the random forest does not move — that gap is the tell, since a forest splits on rank
and does not care about scale. `AvgIpc` is the precedent for the preferred fix: the same quantity
over a 1.4-fold range, kept, where the raw one is dropped.

**evaluate model** — `evaluate.cross_validate_model` →
[EVALUATION.md](EVALUATION.md#cross-validation). Fits a fresh copy of the model
on each fold's training rows and predicts its held-out rows, so every row gets one out-of-fold
prediction. Every row also gets its Mahalanobis distance from its fold's training data and, where the
data carries fingerprints, its Tanimoto distance to the nearest training molecule - the two
applicability domains that work for every model - and linear models additionally get an out-of-fold
Williams plot. The model that is saved is
then refit on **every** row; no metric scores it directly.

**generate report** — `evaluate.generate_report` → [EVALUATION.md](EVALUATION.md#what-a-run-writes).
Writes metrics, out-of-fold predictions, the plots and `run_details.json` to `reports/<run>/`, and the
refit model to `models/<run>.joblib`.

## Choosing a dataset

| `--dataset` | In code | Reads |
|---|---|---|
| `public` (default) | `load_data()` or `load_data(path)` | `data/merged_sources.csv`, or the CSV given by `--data` |
| | `load_data(rebuild=True)`, `--rebuild-data` | the same file, after re-running the merge |
| `internal` | `load_data(dataset='internal')` | the internal file on Dropbox, via `src/load_internal.py` |
| `combined` | `load_data(dataset='combined')` | both of the above, stacked by `src/combine_datasets.py` — see [The combined dataset](LOADDATA.md#the-combined-dataset) |

`--data`, `--build-data` and `--rebuild-data` concern the public file, so they apply to a public run and
to the public half of a combined one. `--build-data` rebuilds and exits; `--rebuild-data` rebuilds and
then trains. `load_data` refuses `--data` or `--rebuild-data` with the internal data, and
`--rebuild-data` with a `--data` other than the default, since the merge writes only that file.
