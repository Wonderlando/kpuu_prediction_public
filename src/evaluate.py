import json
import platform
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from inspect import signature
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdkit
import sklearn
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy import stats
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.columns import FINGERPRINT_BLOCK

from src.plots import (BLUE, GROUPED_LABEL, PERMUTATION_LABEL, PURPLE, RED, SHAP_LABEL,
                       plot_error_vs_mahalanobis, plot_error_vs_tanimoto, plot_error_vs_variance,
                       plot_feature_importance, plot_true_vs_predicted, plot_williams,
                       spearman_with_p)

# Standardized residuals beyond this many residual standard deviations are response outliers
WILLIAMS_RESIDUAL_LIMIT = 3

# A held-out row further from the training centroid than this percentile of its fold's own training
# distances is outside the domain. A percentile of the training data, not a chi-square quantile: the
# features are not multivariate normal, and this is how h* is read off the training rows too.
MAHALANOBIS_PERCENTILE = 95

# The same rule as MAHALANOBIS_PERCENTILE, kept as its own name because the two domains measure
# unrelated things and there is no reason a good cut-off for one is a good cut-off for the other
TANIMOTO_PERCENTILE = 95

# Shuffles of each feature per fold; more steadies the estimate, at a run time linear in the number
IMPORTANCE_REPEATS = 5

# Permutation importance refits nothing but predicts once per feature per shuffle per fold, so its cost
# grows with the feature count. Past this many features a run would spend longer on the chart than on the
# model (a fingerprint block is thousands of columns), so it is skipped with a note instead. The default
# blocks are ~200 features, well inside it.
MAX_IMPORTANCE_FEATURES = 500

class WilliamsNotValid(ValueError):
    """
    A Williams plot cannot be made for this model; the message says why.
    """

class MahalanobisNotValid(ValueError):
    """
    A Mahalanobis applicability domain cannot be measured for this fold; the message says why.
    """

class TanimotoNotValid(ValueError):
    """
    A Tanimoto applicability domain cannot be measured for this fold; the message says why.
    """

@dataclass
class Williams:
    """
    Leverage and standardized residual of one fitted model for every training and test row (table
    columns leverage, std_residual, set), the warning leverage h_star and the effective degrees of
    freedom it is based on.
    """
    table: pd.DataFrame
    h_star: float
    effective_df: float

@dataclass
class Evaluation:
    """
    Out-of-fold predictions for every row, from cross_validate_model.
    preds is a prediction_table, metrics its regression_metrics; scheme describes how the
    predictions were made (saved to run_details.json) and label is a short version for plot titles.
    train_metrics scores the fold models on their own training data, to compare with metrics for overfitting;
    fold_metrics scores each fold on its own. preds carries an ensemble_sd column when the model's
    members each predict on their own; ensemble_note says why it does not.
    williams is the out-of-fold Williams plot data (see held_out_williams), one row per row of X; williams_note
    says why there is none (e.g. a non-linear model) or why it needs care.
    preds also carries mahalanobis and relative_mahalanobis - each held-out row's distance from its fold's
    training centroid, and that distance over the fold's cut-off (see held_out_mahalanobis) - for every
    model, with each fold's cut-off in mahalanobis_cut_offs; mahalanobis_note says why there is none.
    tanimoto and relative_tanimoto are the same for distance to the nearest training molecule by
    fingerprint, with tanimoto_cut_offs and tanimoto_note alongside.
    importance is the out-of-fold permutation importance of every column of X (see fold_importance), most
    important first; importance_note says why there is none.
    shap is the out-of-fold mean |SHAP| of every column (see fold_shap), laid out the same way; shap_note
    says why there is none. The two measure different things - permutation importance asks how much the
    model needs a feature, mean |SHAP| how far the feature moves its predictions, without looking at y -
    so a feature can score high on one and low on the other.
    grouped scores whole groups of correlated features (feature_groups) instead of one column at a time,
    laid out the same way, with n_members and members naming the columns behind each label
    (describe_groups). It is what makes a ranking readable on this feature set, which is full of
    near-duplicates: shuffling one of a pair on its own lets its twin stand in for it, so both look
    unimportant, while shuffling the pair together says what the idea behind them is worth. It is
    produced exactly when importance is, so importance_note covers both.
    """
    preds: pd.DataFrame
    metrics: pd.Series
    scheme: dict
    label: str
    train_metrics: pd.Series
    fold_metrics: pd.DataFrame
    williams: pd.DataFrame | None = None
    williams_note: str | None = None
    ensemble_note: str | None = None
    mahalanobis_cut_offs: list | None = None
    mahalanobis_note: str | None = None
    tanimoto_cut_offs: list | None = None
    tanimoto_note: str | None = None
    importance: pd.DataFrame | None = None
    importance_note: str | None = None
    shap: pd.DataFrame | None = None
    shap_note: str | None = None
    grouped: pd.DataFrame | None = None

def regression_metrics(y_true, y_pred):
    """
    Scores predictions of log10 Kp,uu.
    RMSE, MAE and R² are on the log10 scale; within_2fold and within_3fold are the share of
    predictions within 2x and 3x of the measured Kp,uu.
    """
    # Absolute log10 error is the log of the fold error, so 2-fold means log10(2)
    log_error = np.abs(np.asarray(y_pred) - np.asarray(y_true))
    # Tolerance so float rounding in log10 can't push a prediction exactly 2x (or 3x) off outside the band
    tol = 1e-9
    return pd.Series({
        'rmse': root_mean_squared_error(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'within_2fold': (log_error <= np.log10(2) + tol).mean(),
        'within_3fold': (log_error <= np.log10(3) + tol).mean(),
    })

def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, folds, fingerprints=None,
                         groups=None) -> Evaluation:
    """
    Out-of-fold predictions for every row. For each (train, test) pair of row positions in folds, a
    fresh copy of model is fit on the training rows and predicts the test rows; model itself is left
    unfitted.

    groups, when given, is a label per row that an estimator choosing its own hyperparameters by
    cross-validation can split on, so its inner folds hold out the same series as these outer ones.
    Pass the scaffolds prepare_data returns, not its groups: the outer folds are built on scaffolds,
    and the molecule id would let one chemical series straddle an inner fold boundary.
    It reaches only an estimator whose fit asks for it (group_fit_params); every other model is
    fit exactly as before.

    metrics scores all the predictions pooled, as the plot shows them; fold_metrics scores each fold
    on its own, and train_metrics averages each fold model's score on its own training rows.

    Every fold also gets its Mahalanobis applicability domain (held_out_mahalanobis), which needs nothing
    of the model but its preprocessing and so is measured whatever the estimator. Given fingerprints
    (prepare_data returns them), it gets the Tanimoto domain too (held_out_tanimoto), which compares
    molecules by structure instead; without them, or for a dataset that carries no fingerprint, the
    run says so in tanimoto_note rather than inventing the columns.

    For a linear model it also gathers the out-of-fold Williams plot data (held_out_williams). It warns
    when there is none (non-linear model, or a fold whose input matrix is degenerate), and when a fold's
    h* >= 1: a training row's leverage is at most 1, so the cut-off then lies beyond all the training data.

    It also scores the features on every fold's held-out rows, by two measures that answer different
    questions: permutation importance (fold_importance), unless X has too many features for that to be
    worth the time (importance_support), and mean |SHAP| (fold_shap), unless SHAP cannot explain the
    model (shap_support). It warns about either one it has to skip. Each fold contributes the mean over
    its own held-out rows, so the folds weigh equally however many rows each holds. The gates are
    checked here, before any fitting, so a run cannot half-produce either table.

    Permutation importance is measured twice over: once per feature, and once per group of correlated
    features (grouped_fold_importance). The groups are worked out once, from all of X, not per fold:
    each fold would otherwise get different groups and their scores could not be averaged together at
    all. That uses only how the features correlate with each other and never touches y, so it tells the
    folds nothing about the target.
    """
    preds, fold_metrics, train_metrics, williams, importance, shap_folds = [], [], [], [], [], []
    grouped = []
    williams_note = mahalanobis_note = tanimoto_note = None
    cut_offs, tanimoto_cut_offs = [], []
    if fingerprints is None:
        tanimoto_note = ('No fingerprints were given, so molecules could not be compared by structure; '
                         'pass the fingerprints prepare_data returns to get a Tanimoto domain.')
    ensemble_note = ensemble_support(model)
    importance_note = importance_support(X)
    shap_note = shap_support(model)
    # Said out loud, as the Williams plot does, so a missing chart is noticed while the run happens
    # rather than found later by its absence from the report
    if importance_note:
        warnings.warn(f'No permutation importance: {importance_note}')
    if shap_note:
        warnings.warn(f'No SHAP values: {shap_note}')
    column_groups = None if importance_note else feature_groups(X)
    for i, (train, test) in enumerate(folds):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train],
                                  **group_fit_params(model, None if groups is None else groups.iloc[train]))
        if importance_note is None:
            importance.append(fold_importance(fitted, X.iloc[test], y.iloc[test]))
            grouped.append(grouped_fold_importance(fitted, X.iloc[test], y.iloc[test], column_groups))
        if shap_note is None:
            # Reduced to one number per feature here: the per-row values are what a run would leak if
            # they were kept, and nothing downstream needs them
            shap_folds.append(fold_shap(fitted, X.iloc[train], X.iloc[test]).abs().mean())
        # ddof=1: the members are a sample of the ensemble the bootstrap could have drawn
        spread = None if ensemble_note else member_predictions(fitted, X.iloc[test]).std(axis=1, ddof=1)
        # As for the Williams plot, one fold without a domain means none for the run
        distance = cut_off = None
        if mahalanobis_note is None:
            try:
                distance, cut_off = held_out_mahalanobis(fitted, X, train, test)
                cut_offs.append(cut_off)
            except MahalanobisNotValid as err:
                mahalanobis_note = str(err)
                warnings.warn(f'No Mahalanobis applicability domain: {mahalanobis_note}')
        tanimoto = tanimoto_cut_off = None
        if tanimoto_note is None:
            try:
                tanimoto, tanimoto_cut_off = held_out_tanimoto(fingerprints, train, test)
                tanimoto_cut_offs.append(tanimoto_cut_off)
            except TanimotoNotValid as err:
                tanimoto_note = str(err)
                warnings.warn(f'No Tanimoto applicability domain: {tanimoto_note}')
        fold = prediction_table(y.iloc[test], fitted.predict(X.iloc[test]), ensemble_sd=spread,
                                mahalanobis=distance,
                                relative_mahalanobis=None if distance is None else distance / cut_off,
                                tanimoto=tanimoto,
                                relative_tanimoto=None if tanimoto is None else tanimoto / tanimoto_cut_off
                                ).assign(cv_fold=i)
        preds.append(fold)
        fold_metrics.append(regression_metrics(fold['y_true'], fold['y_pred']))
        train_metrics.append(regression_metrics(y.iloc[train], fitted.predict(X.iloc[train])))
        # One fold without a Williams plot means none for the run, so stop trying after the first failure
        if williams_note is None:
            try:
                williams.append(held_out_williams(fitted, X, y, train, test).assign(cv_fold=i))
            except WilliamsNotValid as err:
                williams_note = str(err)
                warnings.warn(f'No Williams plot: {williams_note}')
    williams = pd.concat(williams) if williams_note is None else None
    if williams is not None and (williams['h_star'] >= 1).any():
        williams_note = (f'h* reaches {williams["h_star"].max():.2f} >= 1, above any training row\'s leverage, so '
                         'the cut-off no longer marks the edge of the training data; use fewer features '
                         '(e.g. continuous ones only) or more regularization.')
        warnings.warn(f'Williams plot: {williams_note}')
    preds = pd.concat(preds)
    # A later fold failing would otherwise leave the earlier folds' rows alone carrying the columns
    if mahalanobis_note is not None:
        preds = preds.drop(columns=['mahalanobis', 'relative_mahalanobis'], errors='ignore')
        cut_offs = None
    if tanimoto_note is not None:
        preds = preds.drop(columns=['tanimoto', 'relative_tanimoto'], errors='ignore')
        tanimoto_cut_offs = None
    return Evaluation(preds.sort_values('fold_error', ascending=False),
                      regression_metrics(preds['y_true'], preds['y_pred']),
                      scheme={'type': 'cross_validation', 'n_test': [len(test) for _, test in folds]},
                      label=f'{len(folds)}-fold CV, out-of-fold predictions',
                      train_metrics=pd.DataFrame(train_metrics).mean(),
                      fold_metrics=pd.DataFrame(fold_metrics).rename_axis('cv_fold'),
                      williams=williams, williams_note=williams_note, ensemble_note=ensemble_note,
                      mahalanobis_cut_offs=cut_offs, mahalanobis_note=mahalanobis_note,
                      tanimoto_cut_offs=tanimoto_cut_offs, tanimoto_note=tanimoto_note,
                      importance=None if importance_note else summarize_importance(importance),
                      importance_note=importance_note,
                      shap=None if shap_note else summarize_importance(shap_folds), shap_note=shap_note,
                      grouped=None if importance_note else describe_groups(summarize_importance(grouped),
                                                                              column_groups))

def importance_support(X: pd.DataFrame):
    """
    None if permutation importance is worth measuring for X, else a message saying why it is not.
    Checked once per run, before any fitting, so a run cannot half-produce the table.
    """
    if X.shape[1] > MAX_IMPORTANCE_FEATURES:
        return (f'{X.shape[1]} features is more than the {MAX_IMPORTANCE_FEATURES} permutation importance '
                'is measured for, since it predicts once per feature per shuffle per fold; model on fewer '
                'blocks (e.g. --blocks physchem pka conditions) to get it.')
    return None

def fold_importance(fitted, X_test: pd.DataFrame, y_test: pd.Series) -> pd.Series:
    """
    How much each feature of X_test matters to the model fitted on this fold's training rows, measured on
    its held-out rows only: the rise in RMSE (log10 units) when that one column is shuffled, averaged over
    IMPORTANCE_REPEATS shuffles. A feature the model leans on scores high; one it ignores scores about 0,
    and a negative score is noise around 0, not evidence the feature hurts.

    Measured on held-out rows because importance on the training rows says how the model was fitted, not
    what it needs to predict a new molecule. Columns the pipeline's preprocessing combines are still
    shuffled one input column at a time, so the score is the importance of a named feature of X, which is
    what the chart can label. Correlated features share the credit and so each look less important than
    they are: shuffling one leaves the other to stand in for it.
    """
    result = permutation_importance(fitted, X_test, y_test, scoring='neg_root_mean_squared_error',
                                    n_repeats=IMPORTANCE_REPEATS, random_state=0, n_jobs=-1)
    return pd.Series(result.importances_mean, index=X_test.columns)

def summarize_importance(folds: list[pd.Series]) -> pd.DataFrame:
    """
    The per-fold importances as one table, most important first: importance is the mean over folds and
    fold_std their standard deviation, which says how much the ranking depends on which rows were held out.
    """
    per_fold = pd.DataFrame(folds)
    return pd.DataFrame({'importance': per_fold.mean(), 'fold_std': per_fold.std()}) \
             .rename_axis('feature').sort_values('importance', ascending=False)

# Features correlating at least this closely are treated as one group by feature_groups. 0.8 puts the
# public data's 197 default features into 141 groups, 114 of them single features; the largest collects
# the 18 descriptors that all measure molecular size (MolWt, HeavyAtomMolWt, NumValenceElectrons, ...)
CORRELATION_THRESHOLD = 0.8

# feature_groups builds a features x features correlation matrix, so its memory grows with the square of
# the feature count. The default blocks (197) and a fingerprint run (1,852) are nothing; every block at
# once (11,103) would be a 123-million-entry matrix, so it refuses rather than exhausting memory
MAX_GROUPING_FEATURES = 3000

def feature_groups(X: pd.DataFrame, threshold: float = CORRELATION_THRESHOLD) -> pd.Series:
    """
    Which group each column of X belongs to, as a Series of group ids indexed by column name.

    Columns are clustered by how strongly they correlate with each other: Spearman, so a monotone
    relationship counts however curved it is, on |rho| so that a mirror-image descriptor groups with its
    twin. Clustering is average-linkage on a distance of 1 - |rho| and cut at 1 - threshold, so every
    column in a group correlates with the rest of it at |rho| >= threshold on average.

    Nothing here looks at the target: this is a statement about the feature set, not about Kp,uu.

    Raises ValueError above MAX_GROUPING_FEATURES columns, where the correlation matrix stops being
    affordable.
    """
    if X.shape[1] > MAX_GROUPING_FEATURES:
        raise ValueError(f'{X.shape[1]} features is past the {MAX_GROUPING_FEATURES} feature_groups will '
                         'correlate; its matrix grows with the square of the feature count. Model on '
                         'fewer blocks to group them.')
    if X.shape[1] == 1:
        return pd.Series([1], index=X.columns)
    # A constant column correlates with nothing, so spearmanr returns NaN for it and says so; 0 leaves
    # it a singleton, which is the right answer, so the warning would only be noise
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', stats.ConstantInputWarning)
        correlation = np.nan_to_num(spearmanr(X).statistic, nan=0.0)
    distance = 1 - np.abs(np.atleast_2d(correlation))
    np.fill_diagonal(distance, 0.0)
    # Averaged with its own transpose so tiny float asymmetries can't make squareform reject it
    distance = (distance + distance.T) / 2
    clusters = fcluster(linkage(squareform(distance, checks=False), method='average'),
                        t=1 - threshold, criterion='distance')
    return pd.Series(clusters, index=X.columns)

def group_label(members) -> str:
    """
    What a group is called on the chart: the feature's own name when it is alone, else the first member
    in X's column order and a count of the rest, as `physchem_TPSA +3`. Deterministic, and unique
    because a feature belongs to one group.
    """
    members = list(members)
    return members[0] if len(members) == 1 else f'{members[0]} +{len(members) - 1}'

def group_members(groups: pd.Series) -> dict[str, list]:
    """
    The columns in each group, keyed by the label the chart and the csv call it. Shared by the scoring
    and the report so a group's bar and its listed members cannot name different things.
    """
    return {group_label(columns): list(columns) for columns in groups.groupby(groups).groups.values()}

def describe_groups(table: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """
    summarize_importance's table with the group behind each label spelled out: n_members, and members
    naming the columns themselves. A label like `physchem_MolWt +17` is all the chart has room for, so
    without this the report would score eighteen descriptors under a name that hides seventeen of them.

    str() because a column name need not be one - a frame built from an array has integer columns.
    """
    members = {label: [str(column) for column in columns]
               for label, columns in group_members(groups).items()}
    return table.assign(n_members=pd.Series({label: len(columns) for label, columns in members.items()}),
                        members=pd.Series({label: ' '.join(columns) for label, columns in members.items()}))

def grouped_fold_importance(fitted, X_test: pd.DataFrame, y_test: pd.Series, groups: pd.Series,
                            n_repeats: int = IMPORTANCE_REPEATS) -> pd.Series:
    """
    What each group of features is worth to a model fitted on this fold's training rows, measured on its
    held-out rows: the rise in RMSE (log10 units) when the whole group is shuffled at once, averaged
    over n_repeats shuffles, indexed by group label.

    Every column in a group is shuffled by the *same* permutation, so the group's columns stay aligned
    with each other and only their link to the rest of the row is broken. That is the whole point:
    shuffling near-duplicates independently would destroy a structure the model never relied on, and
    shuffling them one at a time - what fold_importance does - lets each stand in for the others, which
    is why correlated features each look unimportant there.
    """
    baseline = root_mean_squared_error(y_test, fitted.predict(X_test))
    members = group_members(groups)
    scores = Parallel(n_jobs=-1)(delayed(shuffled_group_rise)(fitted, X_test, y_test, columns, baseline,
                                                              n_repeats)
                                 for columns in members.values())
    return pd.Series(scores, index=list(members))

def shuffled_group_rise(fitted, X_test: pd.DataFrame, y_test: pd.Series, columns: list, baseline: float,
                        n_repeats: int) -> float:
    """
    The mean rise in RMSE over n_repeats shuffles of one group of columns. The rows are permuted on a
    copy that is reused across the repeats, rather than copying X_test each time, because a run does
    this once per group per fold.
    """
    rng = np.random.default_rng(0)
    working = X_test.copy()
    original = X_test[columns].to_numpy()
    rises = []
    for _ in range(n_repeats):
        # One permutation for every column in the group, so they stay aligned with each other
        working[columns] = original[rng.permutation(len(working))]
        rises.append(root_mean_squared_error(y_test, fitted.predict(working)) - baseline)
    return float(np.mean(rises))

# Estimator modules SHAP explains exactly and quickly: its TreeExplainer for forests and the boosters,
# its LinearExplainer for the sklearn linear models. Anything else (a bagged pipeline, the GP, the
# diffusion map) would need the model-agnostic explainer, which costs thousands of predictions per row
SHAP_TREE_MODULES = ('xgboost', 'lightgbm')

def shap_support(model):
    """
    None if SHAP can explain model, else a message saying why it cannot: either shap is not installed
    or the model has no exact explainer.

    Checked once per run, before any fitting, so a run cannot half-produce the table - and so a missing
    shap costs a note rather than a ModuleNotFoundError raised mid-loop, with the fold models already fit.
    """
    try:
        import shap  # noqa: F401  (imported for the check only; fold_shap imports it where it is used)
    except ImportError:
        return ('shap is not installed, so there are no SHAP values; install it with '
                '`conda env update -f environment.yml`.')
    estimator = final_estimator(model)
    if isinstance(estimator, RandomForestRegressor) or type(estimator).__module__.startswith(SHAP_TREE_MODULES):
        return None
    # A linear model, or an average of them: see bagged_linear_shap for why the average is exact too
    if is_linear(model):
        return None
    return (f'{type(estimator).__name__} has no exact SHAP explainer: SHAP covers trees, linear models '
            'and averages of linear models, and anything else needs the model-agnostic explainer, which '
            'costs thousands of predictions per row; try bagged_linear, ridge, random_forest or xgboost.')

def fold_shap(fitted, X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """
    One SHAP value per held-out row per feature, for a model already fitted on X_train: how much that
    feature moved that row's prediction away from the model's average, in log10 Kp,uu units.

    The explainer sees the estimator and the features it was fitted on, after the pipeline's
    preprocessing, so the columns arrive in the ColumnTransformer's order (continuous, then binary)
    under its prefixed names; the prefixes are stripped so each column is named as it is in X. The
    background distribution is the fold's training rows, never the held-out ones.

    A bagged ensemble of linear models is explained as the single linear model its members average to
    (see below), so there are two explainers here rather than three.
    """
    import shap  # imported here, not at the top, so an environment without shap still runs every other report

    estimator = final_estimator(fitted)
    preprocess = fitted[:-1] if hasattr(fitted, 'steps') else None
    if preprocess is None:
        features_train, features_test = X_train, X_test
        names = list(X_test.columns)
    else:
        features_train, features_test = preprocess.transform(X_train), preprocess.transform(X_test)
        # Asked of the transformer rather than read off the frame, so this holds whatever container the
        # preprocessing returns. Only the ColumnTransformer prefixes its names; X's own may not be strings
        names = [name.split('__', 1)[-1] for name in preprocess.get_feature_names_out()]
    if isinstance(estimator, BaggingRegressor):
        # An average of linear models is itself a linear model, so collapse the members into the one
        # they add up to and explain that. Shapley values are linear in the model, so this gives the
        # ensemble's own values exactly, for the price of a single explanation. Bagging may fit each
        # member on a subset of the columns, so each one's coefficients go back to where they came from
        coefficients = np.zeros(np.shape(features_train)[1])
        for member, columns in zip(estimator.estimators_, estimator.estimators_features_):
            coefficients[columns] += member.coef_
        members = len(estimator.estimators_)
        estimator = (coefficients / members,
                     sum(member.intercept_ for member in estimator.estimators_) / members)
    if isinstance(estimator, tuple) or is_linear(estimator):
        # The whole training fold as the background: shap's default masker subsamples it to 100 rows,
        # warns once per fold and shifts the values (by up to 0.003 log10 on the public data)
        masker = shap.maskers.Independent(features_train, max_samples=len(features_train))
        values = shap.LinearExplainer(estimator, masker).shap_values(features_test)
    else:
        values = shap.TreeExplainer(estimator).shap_values(features_test)
    return pd.DataFrame(values, columns=names, index=X_test.index)

# Ensembles whose members each predict the target on their own, so the spread across them means
# something. Boosting sums its trees instead - one tree's output is a correction, not a prediction
ENSEMBLES = (BaggingRegressor, RandomForestRegressor)

def ensemble_support(model):
    """
    None if the spread across model's members is a meaningful uncertainty, else a message saying why
    it is not. Checked once per run, before any fitting, so a run cannot half-produce the column.
    """
    estimator = final_estimator(model)
    if isinstance(estimator, ENSEMBLES):
        return None
    return (f'{type(estimator).__name__} has no independently predicting members, so there is no '
            'ensemble spread; try bagged_linear or random_forest')

def group_fit_params(model, groups):
    """
    Keyword arguments carrying groups to the final estimator, empty unless its fit asks for them.

    Keyed on the signature rather than on a model name, so any estimator that cross-validates
    internally opts in by accepting groups, and no other model's fit call changes.
    """
    estimator = final_estimator(model)
    if groups is None or 'groups' not in signature(type(estimator).fit).parameters:
        return {}
    return {f'{model.steps[-1][0]}__groups': groups} if hasattr(model, 'steps') else {'groups': groups}

# Fitted attributes recording what a solver did, written to run_details.json beside the selection
# they produced. Any estimator that sets them gets them reported; one that does not is unaffected
SOLVER_ATTRIBUTES = ('status_', 'mip_gap_', 'objective_', 'n_cuts_', 'work_')

def selection_details(model):
    """
    What a feature-selecting estimator kept, for run_details.json: the selected columns under their
    own names with their coefficients, and any solver diagnostics. None if it selects no subset.

    An estimator opts in by exposing a boolean support_ over the preprocessed columns. Those are not
    X's columns - the pipeline reorders them - so the names come from the fitted preprocessing, as
    fold_shap gets them.
    """
    estimator = final_estimator(model)
    support = getattr(estimator, 'support_', None)
    if support is None:
        return None
    names = ([name.split('__', 1)[-1] for name in model[:-1].get_feature_names_out()]
             if hasattr(model, 'steps') else [str(i) for i in range(len(support))])
    chosen = np.flatnonzero(support)
    details = {'n_selected': int(chosen.size),
               'selected': {names[i]: round(float(estimator.coef_[i]), 6) for i in chosen}}
    solver = {attribute.removesuffix('_'): getattr(estimator, attribute)
              for attribute in SOLVER_ATTRIBUTES if hasattr(estimator, attribute)}
    if solver:
        details['solver'] = solver
    return details

def member_predictions(fitted, X: pd.DataFrame):
    """
    Every member's prediction for every row of X, as an array of (rows, members).

    The members see the features the estimator sees, after the pipeline's preprocessing. A bagged
    ensemble may also give each member a subset of the columns (estimators_features_), so each one is
    asked only for the columns it was fit on; a forest's trees all see every column.
    """
    estimator = final_estimator(fitted)
    features = preprocessed(fitted, X)
    if isinstance(estimator, BaggingRegressor):
        return np.column_stack([member.predict(features[:, columns]) for member, columns
                                in zip(estimator.estimators_, estimator.estimators_features_)])
    return np.column_stack([tree.predict(features) for tree in estimator.estimators_])

def held_out_mahalanobis(fitted, X: pd.DataFrame, train, test) -> tuple[np.ndarray, float]:
    """
    How far each held-out row sits from the chemistry its fold was trained on: the Mahalanobis
    distance of every test row from the training rows' centroid, and the fold's cut-off, which is the
    MAHALANOBIS_PERCENTILE-th percentile of the training rows' own distances.

    Measured on the features the estimator sees (preprocessed), so it describes the space the model was
    fitted in. The covariance is Ledoit-Wolf shrunk towards a scaled identity: a run can have more
    features than training rows, where the sample covariance is singular and the textbook distance is
    undefined, and the shrinkage intensity is estimated from the data rather than chosen.

    This asks nothing of the estimator itself, only of the preprocessing in front of it, so unlike
    leverage it is available for every model - including the non-linear ones a Williams plot is
    refused for, which is the point of having it.

    Raises MahalanobisNotValid when the training rows carry no usable spread at all (every feature
    constant, or a single training row), since the cut-off is then zero and no row can be placed
    inside or outside it.
    """
    F_train, F_test = (preprocessed(fitted, X.iloc[rows]) for rows in (train, test))
    # LedoitWolf centres on the training mean, which is the centroid the distances are measured from
    covariance = LedoitWolf().fit(F_train)
    # .mahalanobis gives the squared distance; the square root is what the cut-off and the plot use.
    # Clipped at 0 first: a row sitting on the centroid can come back at -1e-17 and sqrt it to nan
    distance_train, distance_test = (np.sqrt(np.maximum(covariance.mahalanobis(F), 0))
                                     for F in (F_train, F_test))
    cut_off = float(np.percentile(distance_train, MAHALANOBIS_PERCENTILE))
    if not cut_off > 0:
        raise MahalanobisNotValid(
            f'The {len(F_train)} training rows are all at distance 0 from their own centroid, so the '
            'cut-off is 0 and nothing can be called inside or outside the domain; the features carry '
            'no spread to measure.')
    return distance_test, cut_off

def tanimoto_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Tanimoto similarity between every row of A and every row of B, as an array of (len(A), len(B)).

    A and B are fingerprints, taken as set if non-zero. For two bit vectors the similarity is
    |A and B| / |A or B|, which the dot product gives directly: the intersection is A @ B.T and the
    union is the two bit counts minus it.

    Two molecules with no bits at all share nothing to compare, so their 0/0 is called 0 rather than
    left as a nan that would quietly propagate into the distance.
    """
    A, B = ((np.asarray(F, dtype=float) != 0).astype(float) for F in (A, B))
    intersection = A @ B.T
    union = A.sum(axis=1)[:, None] + B.sum(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

def held_out_tanimoto(fingerprints: pd.DataFrame, train, test) -> tuple[np.ndarray, float]:
    """
    How unlike the training molecules each held-out molecule is: 1 - its highest Tanimoto similarity
    to any training row, plus the fold's cut-off, the TANIMOTO_PERCENTILE-th percentile of the
    training rows' own nearest-neighbour distances.

    This is the chemist's reading of an applicability domain - "is there anything like this in the
    training set?" - and it is the one measure here that looks at structure rather than at the
    engineered descriptor columns, so it fails differently from leverage and the Mahalanobis distance
    rather than agreeing with them by construction.

    The training distances are leave-one-out: a training molecule's nearest neighbour is itself, at
    similarity 1, which would make every training distance 0 and the cut-off meaningless.

    Takes the fingerprints alone, not a fitted model: the measure asks nothing of the estimator, and
    the fingerprint has to come from the data before feature-block selection drops it, so a run that
    models only physchem descriptors can still be asked this question.

    Raises ValueError when there are fewer than two training rows, or when the cut-off comes out at 0
    because almost every training molecule has an exact structural twin inside the training set.
    """
    bits = (np.asarray(fingerprints, dtype=float) != 0).astype(float)
    if bits.shape[1] == 0:
        raise TanimotoNotValid('The data carries no fingerprint columns, so molecules cannot be compared '
                               'by structure; this dataset gets no Tanimoto applicability domain.')
    F_train, F_test = bits[train], bits[test]
    if len(F_train) < 2:
        raise TanimotoNotValid(f'{len(F_train)} training rows: a nearest-neighbour distance needs at least two.')
    distance_test = 1 - tanimoto_similarity(F_test, F_train).max(axis=1)

    # Leave-one-out on the training rows: blank the diagonal so no row is its own nearest neighbour
    within_train = tanimoto_similarity(F_train, F_train)
    np.fill_diagonal(within_train, -np.inf)
    distance_train = 1 - within_train.max(axis=1)
    cut_off = float(np.percentile(distance_train, TANIMOTO_PERCENTILE))
    if not cut_off > 0:
        raise TanimotoNotValid(
            'The Tanimoto cut-off is 0: almost every training molecule has an identical fingerprint '
            'elsewhere in the training set, so no held-out row can be called unusually far from it.')
    return distance_test, cut_off

def held_out_williams(fitted, X: pd.DataFrame, y: pd.Series, train, test) -> pd.DataFrame:
    """
    The Williams plot data of one cross-validation fold: williams_analysis of the model fitted on the
    train rows, kept for the held-out test rows only, so each row's leverage and residual are measured
    against the model that predicted it. Adds the fold's h_star and effective_df, and relative_leverage
    = leverage / h_star, so rows from folds with slightly different cut-offs share one cut-off of 1.
    Raises WilliamsNotValid as williams_analysis does.
    """
    result = williams_analysis(fitted, X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test])
    held_out = result.table[result.table['set'] == 'test'].drop(columns='set')
    return held_out.assign(h_star=result.h_star, effective_df=result.effective_df,
                           relative_leverage=held_out['leverage'] / result.h_star)

def final_estimator(model):
    """
    The estimator at the end of a pipeline, or model itself if it is not a pipeline.
    """
    return model[-1] if hasattr(model, 'steps') else model

def preprocessed(fitted, X: pd.DataFrame) -> np.ndarray:
    """
    The features the final estimator actually sees: X after the fitted pipeline's preprocessing
    (scaling, imputation, passthrough bits), or X itself when the model is not a pipeline.

    Anything measuring the model's own feature space - member predictions, leverage, the Mahalanobis
    domain - has to work here rather than on the raw columns.
    """
    return np.asarray(fitted[:-1].transform(X) if hasattr(fitted, 'steps') else X, dtype=float)

def is_linear(model) -> bool:
    """
    Whether model predicts a linear function of its (preprocessed) features: any scikit-learn linear
    model, or a bagged ensemble of them, since an average of linear predictors is linear.
    Anything else is treated as non-linear, including models that might be linear under some settings.
    """
    estimator = final_estimator(model)
    if isinstance(estimator, BaggingRegressor):
        return is_linear(estimator.estimator)
    return type(estimator).__module__.startswith('sklearn.linear_model')

# Estimators whose fitted coefficients really are Xc (XcᵀXc + alphaI)⁻¹ Xcᵀ y, so the hat matrix in
# williams_analysis describes the model that was fitted. An L1 or elastic-net penalty does not: its
# alpha scales |beta|, not beta², and putting it in the ridge formula barely shrinks anything - lasso
# at alpha=0.01 then reports ~236 effective parameters against the 69 coefficients it actually keeps
L2_PENALTIES = (LinearRegression, Ridge)

def williams_analysis(model, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> Williams:
    """
    Leverage and standardized residuals of a fitted linear model, for a Williams plot.

    Leverage is computed on the features the estimator actually sees (after the pipeline's preprocessing),
    centered on the training mean for the intercept, using the ridge hat matrix
    H = Xc (XcᵀXc + αI)⁻¹ Xcᵀ + 1/n with the estimator's alpha (0 if it has none). Ridge keeps leverage
    meaningful when there are more features than training rows. The warning leverage is
    h* = 3·df/n, where df = trace(H) is the effective number of parameters.
    Standardized residuals are (y - ŷ) / s, with s = sqrt(RSS_train / (n - df)).

    Raises WilliamsNotValid, with a message for the user, if the model is not linear, if its penalty is
    not the L2 one the hat matrix assumes (see L2_PENALTIES), or if the input matrix is degenerate
    (unregularized with fewer independent rows than features), since leverage is then undefined.
    """
    estimator = final_estimator(model)
    if not is_linear(model):
        raise WilliamsNotValid(f'{type(estimator).__name__} is non-linear; a Williams plot is not valid for this model.')
    base = estimator.estimator if isinstance(estimator, BaggingRegressor) else estimator
    if not isinstance(base, L2_PENALTIES):
        raise WilliamsNotValid(
            f"{type(base).__name__}'s penalty is not the ridge one this leverage assumes, so its hat "
            'matrix would describe a model that was never fitted; a Williams plot is not valid for it.')
    # Ridge's alpha is the L2 penalty of the hat matrix below; LinearRegression has none, so 0
    alpha = getattr(base, 'alpha', 0)

    F_train, F_test = (preprocessed(model, X) for X in (X_train, X_test))
    mean = F_train.mean(axis=0)
    F_train, F_test = F_train - mean, F_test - mean
    n, p = F_train.shape

    if alpha == 0:
        rank = np.linalg.matrix_rank(F_train)
        if rank < p:
            raise WilliamsNotValid(f'The input matrix is degenerate (rank {rank} < {p} features); '
                             'leverage and the Williams plot cannot be calculated.')

    # Each row's x (XcᵀXc + αI)⁻¹ xᵀ, plus 1/n for the intercept
    gram = F_train.T @ F_train + alpha * np.eye(p)
    F_all = np.vstack([F_train, F_test])
    leverage = np.einsum('ij,ji->i', F_all, np.linalg.solve(gram, F_all.T)) + 1 / n
    effective_df = leverage[:n].sum()

    y_all = np.concatenate([y_train.to_numpy(), y_test.to_numpy()])
    residual = y_all - np.concatenate([model.predict(X_train), model.predict(X_test)])
    s = np.sqrt((residual[:n] ** 2).sum() / (n - effective_df))

    # Rows stay in position order: the drug-name index is not a unique key
    table = pd.DataFrame({'leverage': leverage, 'std_residual': residual / s,
                          'set': ['train'] * n + ['test'] * len(X_test)},
                         index=y_train.index.append(y_test.index))
    return Williams(table, h_star=3 * effective_df / n, effective_df=effective_df)

def generate_report(evaluation: Evaluation, report_dir: Path, title: str, model, X: pd.DataFrame, groups,
                    details: dict | None = None, started: float | None = None, overwrite: bool = False):
    """
    Writes an evaluation of model on X to report_dir: metrics.csv, predictions.csv,
    true_vs_predicted.png, error_vs_mahalanobis.png and run_details.json, plus error_vs_tanimoto.png
    when the data carries fingerprints, error_vs_variance.png when the model has
    ensemble members, feature_importance.png and feature_importance.csv when the evaluation has
    permutation importances, grouped_importance.png and grouped_importance.csv with them, shap_importance.png
    and shap_importance.csv when it has SHAP values, and williams.png and williams.csv when the evaluation has Williams plot data. metrics.csv has the mean and standard deviation over
    folds (fold_mean, fold_std) next to each pooled value. run_details.json always records the data's
    shape, the estimator's parameters, the evaluation scheme, metrics and package versions; details
    adds run-specific information (run name, data path, ...) and started (a time.time() value) adds
    the runtime.
    Refuses to write into an existing report_dir unless overwrite is True.
    """
    if report_dir.exists() and not overwrite:
        raise FileExistsError(f'{report_dir} already exists; pick another name or pass overwrite=True')
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluation.metrics.rename('value').to_frame().join(
        evaluation.fold_metrics.agg(['mean', 'std']).T.add_prefix('fold_'))
    metrics.to_csv(report_dir / 'metrics.csv', index_label='metric')
    evaluation.preds.to_csv(report_dir / 'predictions.csv')

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    plot_true_vs_predicted(evaluation.preds, evaluation.metrics, ax, f'{title}\n{evaluation.label}')
    fig.savefig(report_dir / 'true_vs_predicted.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    if 'ensemble_sd' in evaluation.preds:
        # Both panels: log10 units are what the model is fit in, fold error is what a reader of the
        # number cares about
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, fold_scale in zip(axes, (False, True)):
            plot_error_vs_variance(evaluation.preds, ax, None, fold_scale)
        fig.suptitle(f'{title} - error against ensemble spread, {evaluation.label}')
        fig.tight_layout()
        fig.savefig(report_dir / 'error_vs_variance.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    if 'relative_mahalanobis' in evaluation.preds:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, fold_scale in zip(axes, (False, True)):
            plot_error_vs_mahalanobis(evaluation.preds, ax, None, fold_scale)
        fig.suptitle(f'{title} - error against distance from the training data, {evaluation.label}')
        fig.tight_layout()
        fig.savefig(report_dir / 'error_vs_mahalanobis.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    if 'relative_tanimoto' in evaluation.preds:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, fold_scale in zip(axes, (False, True)):
            plot_error_vs_tanimoto(evaluation.preds, ax, None, fold_scale)
        fig.suptitle(f'{title} - error against distance to the nearest training molecule, {evaluation.label}')
        fig.tight_layout()
        fig.savefig(report_dir / 'error_vs_tanimoto.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    details = details or {}
    estimator = final_estimator(model)
    run_details = {
        **details,
        'created': datetime.now().isoformat(timespec='seconds'),
        # unique_molecules counts the distinct values of `groups`: structures for the public data, and the
        # dataset's own identifier where a molecule has none, so for the internal data it counts rows
        'data': {**details.get('data', {}), 'rows': int(X.shape[0]),
                 'unique_molecules': int(pd.Series(groups).nunique()), 'features': int(X.shape[1])},
        'model': {**details.get('model', {}), 'estimator': type(estimator).__name__,
                  'estimator_params': {k: repr(v) for k, v in estimator.get_params(deep=False).items()}},
        'evaluation': evaluation.scheme,
        'metrics': evaluation.metrics.round(4).to_dict(),
        'train_metrics': evaluation.train_metrics.round(4).to_dict(),
        'ensemble': ensemble_details(evaluation),
        'mahalanobis': mahalanobis_details(evaluation),
        'tanimoto': tanimoto_details(evaluation),
        'importance': importance_report(evaluation, report_dir, title),
        'shap': shap_report(evaluation, report_dir, title),
        'grouped': grouped_report(evaluation, report_dir, title),
        'williams': williams_report(evaluation, report_dir, title),
        # rdkit too: a scaffold split groups on the scaffold SMILES it writes, so another version can change the folds
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'scikit-learn': sklearn.__version__, 'rdkit': rdkit.__version__},
    }
    if started is not None:
        run_details['runtime_seconds'] = round(time.time() - started, 1)
    # default=repr so an unusual hyperparameter value can't stop the report being written
    (report_dir / 'run_details.json').write_text(json.dumps(run_details, indent=2, default=repr))

# Features drawn in each importance chart; the rest are still in that chart's csv
IMPORTANCE_TOP_N = 20

def write_importance_chart(table: pd.DataFrame, report_dir: Path, stem: str, title: str, xlabel: str,
                           color=BLUE, unit: str = 'features'):
    """
    Writes <stem>.csv (every row) and <stem>.png (the top IMPORTANCE_TOP_N) to report_dir, for a table
    laid out by summarize_importance. Shared by all three importance reports so the charts cannot drift
    apart - in particular the figure height, which has to follow the number of bars. unit is what the
    rows are, since two of the charts rank features and the third ranks groups of them.
    """
    table.to_csv(report_dir / f'{stem}.csv')
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * min(len(table), IMPORTANCE_TOP_N) + 1.8))
    plot_feature_importance(table, IMPORTANCE_TOP_N, ax, title, color=color, xlabel=xlabel, unit=unit)
    fig.savefig(report_dir / f'{stem}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

def top_features(table: pd.DataFrame) -> dict:
    """
    The charted features and their scores, for run_details.json.
    """
    return {feature: round(float(score), 4)
            for feature, score in table.head(IMPORTANCE_TOP_N)['importance'].items()}

def importance_report(evaluation: Evaluation, report_dir: Path, title: str) -> dict:
    """
    Writes feature_importance.csv (every feature) and feature_importance.png (the top IMPORTANCE_TOP_N)
    to report_dir if evaluation has permutation importances, and returns the summary for
    run_details.json: the top features with their scores, or the note saying why there are none.
    """
    importance = evaluation.importance
    if importance is None:
        return {'note': evaluation.importance_note}
    write_importance_chart(importance, report_dir, 'feature_importance',
                           f'{title}\n{evaluation.label}, permutation importance', PERMUTATION_LABEL)
    return {'method': 'permutation, out-of-fold', 'n_repeats': IMPORTANCE_REPEATS,
            'scoring': 'rise in RMSE (log10 Kp,uu)', 'top_features': top_features(importance)}

def shap_report(evaluation: Evaluation, report_dir: Path, title: str) -> dict:
    """
    The same for the mean |SHAP| table: shap_importance.csv and shap_importance.png, or the note saying
    why there are none.

    Drawn in a different colour from the permutation chart on purpose. The two sit side by side in one
    folder, look alike, and measure different things, so colour is the cue that stops a reader taking
    one for the other at a glance.
    """
    shap = evaluation.shap
    if shap is None:
        return {'note': evaluation.shap_note}
    write_importance_chart(shap, report_dir, 'shap_importance',
                           f'{title}\n{evaluation.label}, mean |SHAP|', SHAP_LABEL, color=PURPLE)
    return {'method': 'mean |SHAP| over held-out rows, out-of-fold', 'scoring': 'log10 Kp,uu',
            'top_features': top_features(shap)}

def grouped_report(evaluation: Evaluation, report_dir: Path, title: str) -> dict:
    """
    The same for the grouped permutation importance: grouped_importance.csv and grouped_importance.png,
    or the note saying why there is none - the same note as the per-feature chart's, the two being
    gated together.

    Its own colour again, and the bars are labelled `<first member> +<n-1>`: a reader who takes this
    chart for feature_importance.png would read a group's score as one feature's, which is the whole
    difference between them. The csv's members column spells out what is behind a `+17`, since the
    chart has no room for eighteen names and the label alone would hide them.
    """
    grouped = evaluation.grouped
    if grouped is None:
        return {'note': evaluation.importance_note}
    write_importance_chart(grouped, report_dir, 'grouped_importance',
                           f'{title}\n{evaluation.label}, grouped permutation importance',
                           GROUPED_LABEL, color=RED, unit='groups')
    return {'method': 'permutation of whole correlated groups, out-of-fold',
            'n_repeats': IMPORTANCE_REPEATS, 'correlation_threshold': CORRELATION_THRESHOLD,
            'n_groups': len(grouped), 'scoring': 'rise in RMSE (log10 Kp,uu)',
            'top_features': top_features(grouped)}

def williams_report(evaluation: Evaluation, report_dir: Path, title: str) -> dict:
    """
    Writes williams.csv and williams.png to report_dir if evaluation has Williams plot data, and returns
    its summary for run_details.json: each fold's h* and effective degrees of freedom and the rows
    flagged, or the note saying why there is no plot.
    """
    williams = evaluation.williams
    if williams is None:
        return {'note': evaluation.williams_note}
    williams.to_csv(report_dir / 'williams.csv')
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_williams(williams, WILLIAMS_RESIDUAL_LIMIT, ax, f'{title}\n{evaluation.label}, Williams plot')
    fig.savefig(report_dir / 'williams.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    per_fold = williams.groupby('cv_fold')[['h_star', 'effective_df']].first()
    return {
        'h_star': per_fold['h_star'].round(4).tolist(), 'effective_df': per_fold['effective_df'].round(2).tolist(),
        'n_outside_domain': int((williams['relative_leverage'] > 1).sum()),
        'n_response_outliers': int((williams['std_residual'].abs() > WILLIAMS_RESIDUAL_LIMIT).sum()),
        **({'note': evaluation.williams_note} if evaluation.williams_note else {}),
    }

def tanimoto_details(evaluation: Evaluation) -> dict:
    """
    What run_details.json records about the Tanimoto applicability domain: the note when there is none,
    otherwise each fold's cut-off, how many held-out rows fell outside it, and whether the distance
    tracks the error.

    median_distance is worth reading beside the Spearman: it is the raw 1 - similarity, so a value near
    0 means the split left close analogues of most test molecules in training and the domain has little
    to flag, while one near 1 means the model was asked about chemistry it had never seen.
    """
    if evaluation.tanimoto_note:
        return {'note': evaluation.tanimoto_note}
    preds = evaluation.preds
    rho, p_value = spearman_with_p(preds['tanimoto'], (preds['y_pred'] - preds['y_true']).abs())
    return {'percentile': TANIMOTO_PERCENTILE,
            'fingerprint_block': FINGERPRINT_BLOCK,
            'cut_off': [round(float(c), 4) for c in evaluation.tanimoto_cut_offs],
            'median_distance': round(float(preds['tanimoto'].median()), 4),
            'n_outside_domain': int((preds['relative_tanimoto'] > 1).sum()),
            'spearman_distance_vs_abs_error': None if rho is None else round(rho, 4),
            'spearman_p_value': None if p_value is None else float(f'{p_value:.3g}')}

def mahalanobis_details(evaluation: Evaluation) -> dict:
    """
    What run_details.json records about the Mahalanobis applicability domain: the note when there is
    none, otherwise each fold's cut-off, how many held-out rows fell outside it, and whether the
    distance tracks the error. That last number is the one to read: it is directly comparable with
    the ensemble's spearman_sd_vs_abs_error on the same run, and near zero means the domain orders
    the predictions no better than chance however many rows it flags.
    """
    if evaluation.mahalanobis_note:
        return {'note': evaluation.mahalanobis_note}
    preds = evaluation.preds
    rho, p_value = spearman_with_p(preds['mahalanobis'], (preds['y_pred'] - preds['y_true']).abs())
    return {'percentile': MAHALANOBIS_PERCENTILE,
            'cut_off': [round(float(c), 4) for c in evaluation.mahalanobis_cut_offs],
            'median_distance': round(float(preds['mahalanobis'].median()), 4),
            'n_outside_domain': int((preds['relative_mahalanobis'] > 1).sum()),
            'spearman_distance_vs_abs_error': None if rho is None else round(rho, 4),
            'spearman_p_value': None if p_value is None else float(f'{p_value:.3g}')}

def ensemble_details(evaluation: Evaluation) -> dict:
    """
    What run_details.json records about the ensemble spread: the note when there is none, otherwise how
    big the spread typically is and whether it tracks the error, so a run can be judged without opening
    the plot. rho near zero means the spread is not a usable confidence measure, whatever its p-value.
    """
    if evaluation.ensemble_note:
        return {'note': evaluation.ensemble_note}
    preds = evaluation.preds
    rho, p_value = spearman_with_p(preds['ensemble_sd'], (preds['y_pred'] - preds['y_true']).abs())
    return {'median_sd': round(float(preds['ensemble_sd'].median()), 4),
            'spearman_sd_vs_abs_error': None if rho is None else round(rho, 4),
            'spearman_p_value': None if p_value is None else float(f'{p_value:.3g}')}

def prediction_table(y: pd.Series, y_pred, **extra):
    """
    Measured and predicted log10 Kp,uu and the fold error, indexed like y and sorted worst first.

    extra adds one column per named per-row array - ensemble_sd, mahalanobis, relative_mahalanobis -
    and skips any whose value is None, so a caller passes the same arguments whether or not the model
    supports them.

    Every column is built from an array, never assigned a Series: the index is the drug name, which
    repeats across source papers, so a label-aligned assignment would reindex and fail (or silently
    multiply the rows) - and the sort below means the caller's order no longer matches anyway.
    """
    preds = pd.DataFrame({'y_true': y.to_numpy(), 'y_pred': np.asarray(y_pred)}, index=y.index)
    for name, values in extra.items():
        if values is not None:
            preds[name] = np.asarray(values)
    preds['fold_error'] = 10 ** (preds['y_pred'] - preds['y_true']).abs()
    return preds.sort_values('fold_error', ascending=False)
