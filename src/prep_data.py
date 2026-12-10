"""
Prepares a dataset for modelling: load, clean, engineer features, split into X / y / groups and
cross-validation folds. The same steps serve every dataset; prepare_data runs all of them after
loading.

load_data is the one entry point for every dataset. The public data is ONE already-merged CSV:
combining the per-paper files is a separate, upstream step owned by src/merge_sources.py, which
writes data/merged_sources.csv. load_data reads that file as it is, unless asked to rebuild it
first (rebuild=True), which is the only time this module runs the merge. merge_sources, for its
part, imports nothing from here.

The internal data is downloaded, as it is, by src/load_internal.py, imported only when it is asked
for, so working with the public data needs neither Dropbox nor its credentials. clean_data then
prepares it exactly like the public data.

Column names come from src/columns.py. The feature step between cleaning and splitting is
src/features.build_features, and the stacking behind dataset='combined' is src/combine_datasets.py;
this module is the only one that imports either, so the pipeline runs one way.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.columns import (COMBINED_ID, DEFAULT_BLOCKS, FINGERPRINT_BLOCK, ID_COL, MOLWT_COL,
                         NON_FEATURES, SCAFFOLD_COL, SMILES_COL, SOURCES_COL, TARGET, block_columns,
                         normalize_columns)
from src.combine_datasets import build_combined_dataset
from src.features import build_features

# Repo root, found from this file's location so it doesn't depend on the working directory
ROOT = Path(__file__).resolve().parents[1]

# Rows at or above this Kp,uu are dropped by default (clean_data's cap_kpuu). Kp,uu above 1 already
# means more unbound drug in brain than in plasma, and the handful of rows at 3 or more are extreme
# enough that the team models without them; pass cap_kpuu=False (main.py --keep-high-kpuu) to keep them
KPUU_CAP = 3.0

# Rows outside this molecular weight range (daltons, inclusive) are dropped by default (clean_data's
# mw_range). Below it are fragments and solvents rather than drugs, above it the few outsized molecules
# the descriptors describe worst; pass mw_range=None (main.py --keep-all-mw) to keep them
MW_RANGE = (200.0, 800.0)

# The column split_columns returns as groups: the structure for the public data, so repeated
# measurements of a molecule share a group; the file's own ID for the internal data, which has no
# structures, so there every row is its own group; and for the two stacked, the column that is
# whichever of those the row has
UNIQUE_ID = {'public': SMILES_COL, 'internal': ID_COL, 'combined': COMBINED_ID}

# The per-paper files the merge reads, and the merged public dataset it writes, relative to the repo root
PARTITIONED_DATA = 'data/partitioned'
MERGED_DATA = 'data/merged_sources.csv'
# Datasets load_data can return
DATASETS = ('public', 'internal', 'combined')
# How cv_folds can split the rows, and into how many folds unless told otherwise
SPLITS = ('scaffold', 'random')
N_FOLDS = 5

def rebuild_merged_data() -> pd.DataFrame:
    """
    Re-runs src/merge_sources on PARTITIONED_DATA and rewrites MERGED_DATA with the result, which
    it also returns. data/partitioned/ is only read; the merge's own writer is the only thing that
    writes under data/.
    """
    # Imported here so that only a rebuild runs the merge
    from src.merge_sources import build_merged_dataset, write_merged_dataset
    merged = build_merged_dataset(ROOT / PARTITIONED_DATA)
    write_merged_dataset(merged, ROOT / MERGED_DATA)
    return merged

def load_data(path: str | Path | None = None, dataset: str = 'public', rebuild: bool = False):
    """
    Loads a dataset in the schema clean_data expects.

    public reads the merged CSV at path, relative to the repo root (default MERGED_DATA), as it
    is. With rebuild=True it first re-runs the merge and rewrites MERGED_DATA (see
    rebuild_merged_data), then reads it the same way; that only works for the default path.
    internal downloads the internal data from Dropbox with src/load_internal.load_internal; it has no
    local file, so neither path nor rebuild applies. combined loads both and stacks them with
    src/combine_datasets.build_combined_dataset, so it needs Dropbox too, and path and rebuild apply
    to its public half.
    """
    if dataset == 'public':
        csv = ROOT / (path or MERGED_DATA)
        if rebuild:
            # The merge writes one file; rebuilding would leave any other path stale and read it anyway
            if csv.resolve() != (ROOT / MERGED_DATA).resolve():
                raise ValueError(f'rebuild only rewrites {MERGED_DATA}, so it cannot rebuild {path}')
            rebuild_merged_data()
        # utf-8-sig strips the byte-order mark at the start of the file
        return pd.read_csv(csv, encoding='utf-8-sig')
    if dataset == 'combined':
        return build_combined_dataset(load_data(path, 'public', rebuild), load_data(dataset='internal'))
    if dataset != 'internal':
        raise ValueError(f'Unknown dataset {dataset!r}; expected one of {DATASETS}')
    if path is not None:
        raise ValueError('path only applies to the public dataset; the internal data lives on Dropbox')
    if rebuild:
        raise ValueError('rebuild only applies to the public dataset; the internal data is not merged here')
    # Imported here so loading the public data needs neither Dropbox nor its credentials
    from src.load_internal import load_internal
    return load_internal()

def within_mw_range(data: pd.DataFrame, mw_range=MW_RANGE) -> pd.DataFrame:
    """
    The rows whose molecular weight lies within mw_range (low, high), both ends included; every row
    when mw_range is None. A step of clean_data, which has already normalized the column names.

    A row whose molecular weight is missing is KEPT, with a warning: not knowing a feature is no
    evidence the molecule is out of range, and clean_data drops rows only over an unusable target.
    Data without MOLWT_COL at all is returned unfiltered, with a warning, so a dataset that does not
    carry the descriptor still runs.
    """
    if mw_range is None:
        return data
    if MOLWT_COL not in data:
        warnings.warn(f'No {MOLWT_COL} column, so the {mw_range[0]:g}-{mw_range[1]:g} molecular weight '
                      'range was not applied and every molecule is kept')
        return data

    mw = pd.to_numeric(data[MOLWT_COL], errors='coerce')
    low, high = mw_range
    unknown = mw.isna()
    if unknown.any():
        warnings.warn(f'Keeping {int(unknown.sum())} rows whose {MOLWT_COL} is missing, so the molecular '
                      f'weight range could not be applied to them: {ID_COL} {data.loc[unknown, ID_COL].tolist()}')
    # Missing weights are kept, so the test is "not known to be outside" rather than mw.between(...)
    outside = ~(mw.between(low, high) | unknown)
    if outside.any():
        warnings.warn(f'Dropping {int(outside.sum())} rows outside the {low:g}-{high:g} molecular weight range '
                      f'({int((mw < low).sum())} below, {int((mw > high).sum())} above); '
                      'clean_data(mw_range=None), or main.py --keep-all-mw, keeps them')
    return data[~outside]

def average_replicates(data: pd.DataFrame) -> pd.DataFrame:
    """
    Collapses repeated measurements - rows that agree on every column but Kp,uu and the drug's name,
    numbers compared at float32 - into one row, whose Kp,uu is the geometric mean of theirs (the mean
    of the log10 Kp,uu a model is fitted to). Structure and assay method are part of that key, so a
    molecule measured by two methods keeps its two rows.
    """
    # Everything but the target and the labels naming the row: a molecule measured twice is one
    # measurement repeated whether or not the two sources spell its name the same way
    key = data[[column for column in data.columns if column not in (TARGET, ID_COL, COMBINED_ID)]]
    # Matched at float32, so that one value written to different precision by two sources - the pKa
    # workbook's sheets differ in the last bits - still matches itself. No descriptor is measured
    # anywhere near 7 significant digits, so this cannot merge two values that genuinely differ
    key = key.astype({column: 'float32' for column in key.select_dtypes('float').columns})
    # dropna=False so that rows match on a missing value too, as the pKa columns have some
    replicate = key.groupby(list(key.columns), sort=False, dropna=False).ngroup()

    repeated = replicate.duplicated()
    if not repeated.any():
        return data
    kept = replicate[repeated].nunique()
    warnings.warn(f'Averaging the Kp,uu of {int(repeated.sum()) + kept} rows that repeat a measurement '
                  f'into {kept} rows (geometric mean)')
    kpuu = 10 ** np.log10(data[TARGET]).groupby(replicate).transform('mean')
    return data[~repeated].assign(**{TARGET: kpuu})

def clean_data(data: pd.DataFrame, cap_kpuu: bool = True, mw_range=MW_RANGE):
    """
    The preprocessing every dataset goes through: normalizes the column names (normalize_columns),
    keeps only the rows whose Kp,uu can be log-transformed, drops the rows at or above KPUU_CAP
    unless cap_kpuu is False and the rows outside mw_range (None keeps every molecular weight),
    drops the merge's source column, averages repeated measurements (average_replicates), then
    drops the columns that carry no information. Its output is not yet model features:
    src/features.build_features makes them.

    The row filters and the averaging are applied before the constant columns are found, not after:
    losing rows can leave a column with one value, and such a column has to go for the same reason
    any constant one does.

    A molecule measured by different methods, or with different conditions, still keeps one row per
    measurement, so it can appear several times with different targets. The scaffold split of
    cv_folds keeps those rows in one fold.
    """
    data = normalize_columns(data)

    # Kp,uu is still linear here (the merge converts the log10 sources; split_columns takes the log10),
    # and log10 needs a positive number. A 0 may mean below quantification, so the row is dropped rather
    # than given an invented small value; text such as '<0.001' counts as missing
    kpuu = pd.to_numeric(data[TARGET], errors='coerce')
    usable = kpuu > 0
    if not usable.all():
        warnings.warn(f'Dropping {int((~usable).sum())} rows whose Kp,uu is not a positive number: '
                      f'{ID_COL} {data.loc[~usable, ID_COL].tolist()}')
    data = data[usable].assign(**{TARGET: kpuu[usable]})

    if cap_kpuu:
        within = data[TARGET] < KPUU_CAP
        if not within.all():
            warnings.warn(f'Dropping {int((~within).sum())} rows with Kp,uu >= {KPUU_CAP:g} '
                          f'(clean_data(cap_kpuu=False), or main.py --keep-high-kpuu, keeps them)')
        data = data[within]

    data = within_mw_range(data, mw_range)

    # The internal data has no such column. Dropped before the rows are matched, so that two sources
    # reporting the same measurement are still recognised as the same row
    data = data.drop(columns=SOURCES_COL, errors='ignore')

    data = average_replicates(data)

    features = data.drop(columns=list(NON_FEATURES), errors='ignore')
    # A constant column cannot help any model; all-NaN columns are constant too
    uninformative = features.columns[features.nunique() <= 1]
    return data.drop(columns=uninformative)

def cv_folds(data: pd.DataFrame, split: str = 'scaffold', n_folds: int = N_FOLDS):
    """
    Cross-validation folds over the rows of data, as (train, test) arrays of row positions; they index
    the X and y split_columns makes from the same data too.

    scaffold, the default, keeps every SCAFFOLD_COL group in one fold, so a whole chemical series - and with it every repeat of a molecule - is held out together.
    Folds get equal numbers of scaffolds, not of rows, so their sizes vary. random is plain shuffled
    K-fold: repeats and close analogues then sit on both sides of a fold, which flatters the scores.
    """
    if split == 'random':
        return list(KFold(n_folds, shuffle=True, random_state=0).split(data))
    if split != 'scaffold':
        raise ValueError(f'Unknown split {split!r}; expected one of {SPLITS}')
    if SCAFFOLD_COL not in data or data[SCAFFOLD_COL].isna().any():
        raise ValueError(f'A scaffold split needs a {SCAFFOLD_COL} for every row, and this data lacks some; '
                         "use split='random' (--split random) instead")
    return list(GroupKFold(n_folds, shuffle=True, random_state=0).split(data, groups=data[SCAFFOLD_COL]))

def split_columns(data: pd.DataFrame, unique_id: str = SMILES_COL):
    """
    Splits cleaned data into features X, target y (log10 Kp,uu) and groups, the unique_id column
    (UNIQUE_ID gives it per dataset). Scaling is left to the model pipeline so it is fit only on
    training data.

    Rows are indexed by drug name for readability. In the public data that index is NOT unique -
    the same molecule appears under several names across sources - so use `groups` whenever you
    need to identify a molecule.
    """
    data = data.set_index(ID_COL, drop=False)
    y = np.log10(data[TARGET]).rename('log_kpuu')
    groups = data[unique_id]
    X = data.drop(columns=list(NON_FEATURES), errors='ignore')

    missing = X.isna()
    if missing.any().any():
        warnings.warn(
            f'{int(missing.sum().sum())} missing feature values in {int(missing.any(axis=1).sum())} rows '
            f'and {int(missing.any().sum())} columns; they will be KNN-imputed in the model pipeline'
        )
    return X, y, groups

def prepare_data(data: pd.DataFrame, dataset: str = 'public', blocks=None, split: str = 'scaffold',
                 n_folds: int = N_FOLDS, terms=(), cap_kpuu: bool = True, mw_range=MW_RANGE,
                 features=None):
    """
    Every step between loading and modelling: clean_data (dropping Kp,uu at or above KPUU_CAP unless
    cap_kpuu is False, and molecular weights outside mw_range), the feature step
    (src/features.build_features, keeping blocks, default DEFAULT_BLOCKS there, and adding any terms),
    then X / y / groups (split_columns) and the cross-validation folds (cv_folds). features names a
    set in features.FEATURE_SETS, cutting the blocks down to a few named columns.
    Returns X, y, groups, folds, fingerprints and scaffolds.

    fingerprints is the FINGERPRINT_BLOCK bits of the cleaned rows, for the Tanimoto applicability
    domain (evaluate.held_out_tanimoto). It is taken before the feature step, because select_blocks
    drops it for any run that does not model fingerprints - which the default run does not - and the
    domain should not depend on what a run happens to model. It lines up with X row for row, and has
    no columns at all for a dataset that carries no fingerprint.

    scaffolds is the Scaffold_ID of every row, indexed like X, or None for data that carries none.
    It is the column a scaffold split groups on - NOT groups, which identifies the molecule - and it
    is here for an estimator that cross-validates inside its own fit, such as sparse_regression_cv,
    so its inner folds hold out the same chemical series the outer ones do. On the public data that
    is 197 scaffolds against 299 distinct structures, so the two are not interchangeable.
    """
    cleaned = clean_data(data, cap_kpuu, mw_range)
    fingerprints = block_columns(cleaned, FINGERPRINT_BLOCK)
    data = build_features(cleaned, DEFAULT_BLOCKS if blocks is None else blocks, terms, features)
    X, y, groups = split_columns(data, unique_id=UNIQUE_ID[dataset])
    # Indexed like X (split_columns indexes on the drug name) so a caller can slice both the same way
    scaffolds = (data.set_index(ID_COL, drop=False)[SCAFFOLD_COL] if SCAFFOLD_COL in data else None)
    return X, y, groups, cv_folds(data, split, n_folds), fingerprints, scaffolds

if __name__ == '__main__':
    # Run from the repo root as python -m src.prep_data, so that the src.* imports resolve
    X, y, groups, folds, fingerprints, scaffolds = prepare_data(load_data())
    print(f'X: {X.shape}, y: {y.shape}, unique molecules: {groups.nunique()}, '
          f'test fold sizes: {[len(test) for _, test in folds]}, '
          f'fingerprint bits: {fingerprints.shape[1]}')
