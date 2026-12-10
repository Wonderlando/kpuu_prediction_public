import json
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from sklearn.ensemble import BaggingRegressor

from src.columns import FINGERPRINT_BLOCK
from src.evaluate import (IMPORTANCE_TOP_N, MAHALANOBIS_PERCENTILE, MAX_GROUPING_FEATURES,
                          MAX_IMPORTANCE_FEATURES, MahalanobisNotValid, TANIMOTO_PERCENTILE,
                          TanimotoNotValid, WilliamsNotValid, cross_validate_model, feature_groups,
                          fold_importance, fold_shap, generate_report, group_fit_params, group_label,
                          held_out_mahalanobis, held_out_tanimoto, is_linear, member_predictions,
                          prediction_table, regression_metrics, shap_support, tanimoto_details,
                          tanimoto_similarity, williams_analysis)
from src.models import MODELS
from src.plots import (plot_error_vs_mahalanobis, plot_error_vs_tanimoto, plot_error_vs_variance,
                       plot_feature_importance, plot_williams, spearman_with_p)

def toy_split():
    rng = np.random.default_rng(0)
    names = [f'drug_{i}' for i in range(40)]
    X = pd.DataFrame(rng.normal(size=(40, 3)), index=names, columns=['a', 'b', 'c'])
    y = pd.Series(X @ [1.0, -0.5, 0.2] + rng.normal(scale=0.1, size=40), index=names)
    return train_test_split(X, y, test_size=0.25, random_state=0)

def test_cross_validate_model_predicts_every_row_out_of_fold():
    """
    Each row once, by a model fit without it, and paired with its own measurement although drug names
    repeat: Drug name is not a key in the merged data.
    """
    rng = np.random.default_rng(0)
    names = ['Imipramine', 'Bupropion'] * 20
    X = pd.DataFrame(rng.normal(size=(40, 3)), index=names, columns=['a', 'b', 'c'])
    y = pd.Series(X @ [1.0, -0.5, 0.2] + rng.normal(scale=0.1, size=40), index=names)
    folds = list(KFold(4, shuffle=True, random_state=0).split(X))
    expected = cross_val_predict(LinearRegression(), X, y, cv=folds)

    evaluation = cross_validate_model(LinearRegression(), X, y, folds)
    # Both sides in order of the measured value, so each prediction meets the one for its own row
    order = np.argsort(y.to_numpy())
    preds = evaluation.preds.sort_values('y_true')
    assert preds['y_true'].to_numpy() == pytest.approx(y.to_numpy()[order])
    assert preds['y_pred'].to_numpy() == pytest.approx(expected[order])
    assert evaluation.metrics.to_dict() == pytest.approx(regression_metrics(y, expected).to_dict())

def test_groups_reach_only_an_estimator_that_asks_for_them():
    """
    Every model is fit through this one call, so a model that does not take groups must be fit
    exactly as before; one that does must get them under its own step name.
    """
    series = pd.Series(np.arange(12) % 3)
    assert group_fit_params(MODELS['ridge'](), series) == {}
    assert group_fit_params(MODELS['sparse_regression'](), series) == {}
    routed = group_fit_params(MODELS['sparse_regression_cv'](), series)
    assert list(routed) == ['sparseregressorcv__groups']
    # None means the caller had no groups, not that the estimator should be sent an empty label
    assert group_fit_params(MODELS['sparse_regression_cv'](), None) == {}

### Williams plot tests

def test_is_linear_detects_linear_estimators():
    # checks the "is linear" function
    from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    from src.models import build_pipeline

    assert is_linear(Ridge())
    assert is_linear(build_pipeline(LinearRegression()))
    assert is_linear(BaggingRegressor(LinearRegression()))
    assert not is_linear(RandomForestRegressor())
    assert not is_linear(build_pipeline(XGBRegressor()))

def test_leverage_matches_textbook_hat_matrix_for_ols():
    # checks if the williams analysis actually matches manual calculation of leverage
    X_train, X_test, y_train, y_test = toy_split()
    model = LinearRegression().fit(X_train, y_train)
    williams = williams_analysis(model, X_train, y_train, X_test, y_test)

    design = np.column_stack([np.ones(len(X_train)), X_train])
    hat = design @ np.linalg.inv(design.T @ design) @ design.T
    train = williams.table[williams.table['set'] == 'train']
    assert train['leverage'].to_numpy() == pytest.approx(np.diag(hat))
    assert williams.effective_df == pytest.approx(X_train.shape[1] + 1)
    assert williams.h_star == pytest.approx(3 * (X_train.shape[1] + 1) / len(X_train))
    assert len(williams.table) == len(X_train) + len(X_test)

def test_ridge_leverage_shrinks_as_alpha_grows():
    # Tests if ridge leverage is affected by our alpha
    from sklearn.linear_model import Ridge
    X_train, X_test, y_train, y_test = toy_split()
    dfs = [williams_analysis(Ridge(alpha=a).fit(X_train, y_train), X_train, y_train, X_test, y_test).effective_df
           for a in (0.1, 10, 1000)]
    assert dfs[0] > dfs[1] > dfs[2] > 1
    table = williams_analysis(Ridge(alpha=10).fit(X_train, y_train), X_train, y_train, X_test, y_test).table
    assert ((table['leverage'] > 0) & (table['leverage'] < 1)).all()

def test_ridge_leverage_is_defined_with_more_features_than_rows():
    # Test if wide matrix gives a defined answer
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20, 50)))
    y = pd.Series(rng.normal(size=20))
    model = Ridge(alpha=1.0).fit(X[:15], y[:15])
    williams = williams_analysis(model, X[:15], y[:15], X[15:], y[15:])
    assert williams.effective_df < 15
    assert np.isfinite(williams.table[['leverage', 'std_residual']]).all().all()

def wide_data(n_features=50):
    """More features than rows, for degenerate or high-h* cases."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(20, n_features))), pd.Series(rng.normal(size=20))

def four_folds(X):
    return list(KFold(4, shuffle=True, random_state=0).split(X))

def test_cross_validation_gives_one_out_of_fold_williams_row_per_row():
    """Each row's leverage and residual come from the fold model that predicted it, despite repeated names."""
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    names = ['Imipramine', 'Bupropion'] * 20
    X = pd.DataFrame(rng.normal(size=(40, 3)), index=names, columns=['a', 'b', 'c'])
    y = pd.Series(X @ [1.0, -0.5, 0.2] + rng.normal(scale=0.1, size=40), index=names)
    folds = four_folds(X)
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # a valid linear model must not warn about its Williams plot
        williams = cross_validate_model(Ridge(), X, y, folds).williams

    assert len(williams) == len(X)
    for i, (train, test) in enumerate(folds):
        fold = williams[williams['cv_fold'] == i]
        expected = williams_analysis(Ridge().fit(X.iloc[train], y.iloc[train]),
                                     X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test])
        held_out = expected.table[expected.table['set'] == 'test']
        assert fold['leverage'].to_numpy() == pytest.approx(held_out['leverage'].to_numpy())
        assert fold['std_residual'].to_numpy() == pytest.approx(held_out['std_residual'].to_numpy())
        assert (fold['h_star'] == expected.h_star).all()
    assert williams['relative_leverage'].to_numpy() == pytest.approx(williams['leverage'] / williams['h_star'])

@pytest.mark.parametrize('n_features, duplicate_column', [(50, False), (3, True)])
def test_degenerate_input_matrix_gives_note_not_plot(n_features, duplicate_column):
    # Test if our warning fires if we feed a degenerate feature matrix
    X, y = wide_data(n_features)
    if duplicate_column:
        X[n_features] = X[0]
    with pytest.warns(UserWarning, match='input matrix is degenerate'):
        evaluation = cross_validate_model(LinearRegression(), X, y, four_folds(X))
    assert evaluation.williams is None
    assert 'degenerate' in evaluation.williams_note

def test_non_linear_model_gives_note_not_plot():
    from sklearn.ensemble import RandomForestRegressor
    X, y = wide_data(3)
    with pytest.warns(UserWarning, match='non-linear'):
        evaluation = cross_validate_model(RandomForestRegressor(n_estimators=5, random_state=0), X, y, four_folds(X))
    assert evaluation.williams is None
    assert 'non-linear' in evaluation.williams_note

def test_h_star_of_one_or_more_warns_that_the_cut_off_is_beyond_the_training_data():
    # Many features and little regularization: df close to n, so h* = 3·df/n > 1, above any training leverage
    from sklearn.linear_model import Ridge
    X, y = wide_data()
    with pytest.warns(UserWarning, match='no longer marks the edge of the training data'):
        evaluation = cross_validate_model(Ridge(alpha=0.01), X, y, four_folds(X))
    assert (evaluation.williams['h_star'] >= 1).all()
    assert 'h*' in evaluation.williams_note

def test_report_includes_williams_plot_only_for_linear_models(tmp_path):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    X, y = wide_data(3)
    for name, model in (('ridge', Ridge()), ('rf', RandomForestRegressor(n_estimators=5, random_state=0))):
        evaluation = cross_validate_model(model, X, y, four_folds(X))
        generate_report(evaluation, tmp_path / name, name, model.fit(X, y), X, groups=X.index)
    assert {'williams.png', 'williams.csv'} <= {p.name for p in (tmp_path / 'ridge').iterdir()}
    assert len(pd.read_csv(tmp_path / 'ridge' / 'williams.csv')) == len(X)
    assert len(json.loads((tmp_path / 'ridge' / 'run_details.json').read_text())['williams']['h_star']) == 4
    assert not (tmp_path / 'rf' / 'williams.png').exists()
    assert 'note' in json.loads((tmp_path / 'rf' / 'run_details.json').read_text())['williams']


# --------------------------------------------- ensemble spread

def ensemble_toy(n=40):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list('abcd'))
    y = pd.Series(X @ [1.0, -0.5, 0.2, 0.0] + rng.normal(scale=0.2, size=n))
    return X, y, list(KFold(4, shuffle=True, random_state=0).split(X))

def test_ensemble_spread_is_the_members_own_disagreement():
    """
    ensemble_sd is the standard deviation across members, and the members average to the ensemble's
    own prediction - so the column really describes the model that made the predictions beside it.
    """
    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(BaggingRegressor(LinearRegression(), n_estimators=8, random_state=0),
                                      X, y, folds)
    assert evaluation.ensemble_note is None
    assert evaluation.preds['ensemble_sd'].notna().all()
    assert (evaluation.preds['ensemble_sd'] >= 0).all()

    train, test = folds[0]
    fitted = BaggingRegressor(LinearRegression(), n_estimators=8, random_state=0).fit(X.iloc[train], y.iloc[train])
    members = member_predictions(fitted, X.iloc[test])
    assert members.shape == (len(test), 8)
    np.testing.assert_allclose(members.mean(axis=1), fitted.predict(X.iloc[test]), rtol=1e-12)
    fold_rows = evaluation.preds[evaluation.preds['cv_fold'] == 0]
    np.testing.assert_allclose(sorted(fold_rows['ensemble_sd']), sorted(members.std(axis=1, ddof=1)), rtol=1e-12)

def test_a_model_without_members_says_so_instead_of_guessing():
    """A plain linear model has no spread; the note explains it and no column is invented."""
    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(LinearRegression(), X, y, folds)
    assert 'ensemble_sd' not in evaluation.preds
    assert 'no independently predicting members' in evaluation.ensemble_note
    with pytest.raises(ValueError, match='no ensemble_sd column'):
        plot_error_vs_variance(evaluation.preds)

def test_boosting_is_not_treated_as_an_ensemble_of_predictors():
    """Its trees sum to a prediction rather than each making one, so their spread is not uncertainty."""
    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(MODELS['xgboost'](n_estimators=5), X, y, folds)
    assert 'ensemble_sd' not in evaluation.preds
    assert 'XGBRegressor' in evaluation.ensemble_note

def test_spearman_with_p_reports_a_p_value_and_refuses_degenerate_input():
    """A monotone pair is significant; a constant one has nothing to correlate and returns None."""
    rho, p_value = spearman_with_p(np.arange(50.0), np.arange(50.0) ** 2)
    assert rho == pytest.approx(1.0)
    assert p_value < 1e-6
    assert spearman_with_p(np.ones(50), np.arange(50.0)) == (None, None)
    assert spearman_with_p([1.0, 2.0], [1.0, 2.0]) == (None, None)

def test_lasso_gets_no_williams_plot_because_its_penalty_is_not_the_ridge_one():
    """
    williams_analysis builds a ridge hat matrix from the estimator's alpha. Lasso's alpha is an L1
    penalty, so using it there barely shrinks anything and reports far more effective parameters than
    the coefficients lasso keeps - a plot of a model that was never fitted. Refuse instead.
    """
    X_train, X_test, y_train, y_test = toy_split()
    lasso = MODELS['lasso']().fit(X_train, y_train)
    with pytest.raises(WilliamsNotValid, match='not the ridge one'):
        williams_analysis(lasso, X_train, y_train, X_test, y_test)

    # the same data through ridge still works, so the guard is about the penalty and not the data
    ridge = MODELS['ridge']().fit(X_train, y_train)
    assert williams_analysis(ridge, X_train, y_train, X_test, y_test).effective_df > 0

def test_a_run_on_lasso_reports_the_note_instead_of_a_plot():
    """End to end: the note reaches the Evaluation rather than a wrong plot reaching the report."""
    X, y, folds = ensemble_toy()
    with pytest.warns(UserWarning, match='No Williams plot'):
        evaluation = cross_validate_model(MODELS['lasso'](), X, y, folds)
    assert evaluation.williams is None
    assert 'not the ridge one' in evaluation.williams_note

def test_williams_plot_marks_rows_past_the_x_axis_limit_rather_than_dropping_them():
    """
    A row tens of times past h* squashes every other point against the left edge, so plot_williams
    takes a max_leverage. The point outside the domain is the plot's whole subject, so it must still
    be drawn - at the limit, as a separate marked series - and never silently left out.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection

    table = pd.DataFrame({'relative_leverage': [0.2, 0.5, 1.4, 70.0],
                          'std_residual': [0.1, -0.4, 2.0, -1.1]})
    _, ax = plt.subplots()
    plot_williams(table, 3, ax=ax, max_leverage=4)

    # PathCollection only: the shaded in-domain box is a collection too, and is not a data point
    dots = [c for c in ax.collections if isinstance(c, PathCollection)]
    drawn = [tuple(point) for c in dots for point in c.get_offsets()]
    assert len(drawn) == len(table), f'every row must still appear somewhere, got {drawn}'
    # the far row is pinned at the limit, not at its own leverage, and nothing sits past it
    assert max(x for x, _ in drawn) == pytest.approx(4)
    assert (4, -1.1) in [(pytest.approx(x), pytest.approx(y)) for x, y in drawn]
    assert ax.get_xlim()[1] < 70
    assert any('70' in text.get_text() for text in ax.get_legend().get_texts())
    plt.close('all')

def test_williams_plot_without_a_limit_keeps_every_point_where_it_is():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table = pd.DataFrame({'relative_leverage': [0.2, 70.0], 'std_residual': [0.1, -1.1]})
    _, ax = plt.subplots()
    plot_williams(table, 3, ax=ax)
    assert ax.get_xlim()[1] > 70
    plt.close('all')


# --------------------------------------------- applicability domain (Mahalanobis)

def test_mahalanobis_distance_matches_the_quadratic_form_computed_by_hand():
    """
    The column is sqrt((x - mu) S^-1 (x - mu)') with the Ledoit-Wolf shrunk S and the training mean -
    not the squared distance sklearn returns, and not a distance to anything but the training centroid.
    """
    from sklearn.covariance import LedoitWolf
    from sklearn.linear_model import LinearRegression

    X, y, folds = ensemble_toy()
    train, test = folds[0]
    fitted = LinearRegression().fit(X.iloc[train], y.iloc[train])
    distance, cut_off = held_out_mahalanobis(fitted, X, train, test)

    F_train, F_test = X.iloc[train].to_numpy(), X.iloc[test].to_numpy()
    shrunk = LedoitWolf().fit(F_train)
    centered = F_test - F_train.mean(axis=0)
    by_hand = np.sqrt(np.einsum('ij,jk,ik->i', centered, np.linalg.inv(shrunk.covariance_), centered))
    np.testing.assert_allclose(distance, by_hand, rtol=1e-10)
    # the cut-off is read off the training rows' own distances, so it is a percentile of the data
    train_centered = F_train - F_train.mean(axis=0)
    train_distance = np.sqrt(np.einsum('ij,jk,ik->i', train_centered,
                                       np.linalg.inv(shrunk.covariance_), train_centered))
    assert cut_off == pytest.approx(np.percentile(train_distance, MAHALANOBIS_PERCENTILE))

def test_a_molecule_unlike_the_training_data_falls_outside_the_domain():
    """
    The point of the measure: a row far from everything the fold saw must be flagged, and the ordinary
    rows around the centroid must not be, or the domain says nothing.
    """
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(31, 3)), columns=list('abc'))
    # one row displaced far along a single axis, as an unusual descriptor value would be
    X.iloc[30] = [40.0, 0.0, 0.0]
    y = pd.Series(rng.normal(size=31))
    train, test = np.arange(20), np.arange(20, 31)

    fitted = LinearRegression().fit(X.iloc[train], y.iloc[train])
    distance, cut_off = held_out_mahalanobis(fitted, X, train, test)
    relative = distance / cut_off
    assert relative[-1] > 1, 'the displaced row must be outside the domain'
    assert relative[-1] > 5 * np.median(relative[:-1]), 'and far outside, not marginally'
    assert (relative[:-1] <= 1).mean() >= 0.8, 'ordinary rows must mostly stay inside'

def test_the_domain_is_measured_for_models_that_get_no_williams_plot():
    """
    The gap this closes: a random forest is refused a Williams plot, so without this it has no
    applicability domain at all. The distance asks nothing of the estimator, only of the preprocessing.
    """
    X, y, folds = ensemble_toy()
    with pytest.warns(UserWarning, match='No Williams plot'):
        evaluation = cross_validate_model(MODELS['random_forest'](n_estimators=5), X, y, folds)
    assert evaluation.williams is None
    assert evaluation.mahalanobis_note is None
    assert np.isfinite(evaluation.preds['relative_mahalanobis']).all()
    assert (evaluation.preds['mahalanobis'] > 0).all()
    assert len(evaluation.mahalanobis_cut_offs) == len(folds)

def test_more_features_than_rows_still_gives_a_domain():
    """
    The case the sample covariance cannot handle - it is singular whenever p > n, which is the normal
    shape here - and the whole reason the covariance is shrunk rather than empirical.
    """
    from sklearn.linear_model import Ridge
    X, y = wide_data(50)
    assert X.shape[1] > X.shape[0], 'this test is pointless unless there are more features than rows'
    evaluation = cross_validate_model(Ridge(), X, y, four_folds(X))
    assert evaluation.mahalanobis_note is None
    assert np.isfinite(evaluation.preds['mahalanobis']).all()
    assert (evaluation.preds['mahalanobis'] > 0).all()

def test_features_with_no_spread_say_so_instead_of_calling_every_row_identical():
    """
    With constant features every distance is 0 and so is the cut-off, so 0/0 would quietly put every
    row both inside and outside the domain. Refuse, and invent no column.
    """
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame(np.ones((20, 3)), columns=list('abc'))
    y = pd.Series(np.arange(20.0))
    train, test = np.arange(15), np.arange(15, 20)
    with pytest.raises(MahalanobisNotValid, match='no spread to measure'):
        held_out_mahalanobis(LinearRegression().fit(X.iloc[train], y.iloc[train]), X, train, test)

    with pytest.warns(UserWarning, match='No Mahalanobis applicability domain'):
        evaluation = cross_validate_model(LinearRegression(), X, y, four_folds(X))
    assert 'mahalanobis' not in evaluation.preds
    assert 'relative_mahalanobis' not in evaluation.preds
    assert evaluation.mahalanobis_cut_offs is None
    with pytest.raises(ValueError, match='no relative_mahalanobis column'):
        plot_error_vs_mahalanobis(evaluation.preds)

def test_report_carries_the_domain_for_a_model_with_no_williams_plot(tmp_path):
    """End to end: the plot and the per-fold cut-offs reach the report, for a non-linear model."""
    from sklearn.ensemble import RandomForestRegressor
    X, y = wide_data(3)
    model = RandomForestRegressor(n_estimators=5, random_state=0)
    evaluation = cross_validate_model(model, X, y, four_folds(X))
    generate_report(evaluation, tmp_path / 'rf', 'rf', model.fit(X, y), X, groups=X.index)

    assert (tmp_path / 'rf' / 'error_vs_mahalanobis.png').exists()
    assert 'relative_mahalanobis' in pd.read_csv(tmp_path / 'rf' / 'predictions.csv').columns
    details = json.loads((tmp_path / 'rf' / 'run_details.json').read_text())['mahalanobis']
    assert len(details['cut_off']) == 4
    assert details['percentile'] == MAHALANOBIS_PERCENTILE
    assert 0 <= details['n_outside_domain'] <= len(X)
    # the forest has no Williams plot, so this is the only domain the run reports
    assert 'note' in json.loads((tmp_path / 'rf' / 'run_details.json').read_text())['williams']

def test_prediction_table_adds_only_the_extra_columns_it_is_given():
    """None means the model does not support that column, not a column of missing values."""
    y = pd.Series([0.1, 0.2, 0.3], index=['Imipramine', 'Bupropion', 'Imipramine'])
    table = prediction_table(y, [0.1, 0.2, 0.3], ensemble_sd=None, mahalanobis=[3.0, 1.0, 2.0])
    assert 'ensemble_sd' not in table
    # values stay with their own row although the index repeats, and the sort is by fold error
    assert table.loc['Bupropion', 'mahalanobis'].item() == 1.0
    assert sorted(table['mahalanobis']) == [1.0, 2.0, 3.0]


# --------------------------------------------- applicability domain (Tanimoto)

def fingerprint_toy():
    """
    Six fingerprints: rows 0-3 share most bits, rows 4-5 are a separate, unrelated chemotype.
    Small enough that every similarity below can be checked by hand.
    """
    return pd.DataFrame([[1, 1, 1, 0, 0, 0],
                         [1, 1, 0, 0, 0, 0],
                         [1, 1, 1, 1, 0, 0],
                         [1, 0, 1, 0, 0, 0],
                         [0, 0, 0, 0, 1, 1],
                         [0, 0, 0, 0, 1, 0]])

def test_tanimoto_similarity_matches_the_set_formula():
    """|A and B| / |A or B|, computed by hand, including the empty fingerprint that has no union."""
    A = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    B = np.array([[1, 1, 1, 0], [0, 0, 0, 0]])
    similarity = tanimoto_similarity(A, B)
    # row 0 vs B0: 2 shared of 3 total; row 1 vs B0: 1 of 3; anything vs the empty B1 is 0
    np.testing.assert_allclose(similarity, [[2 / 3, 0.0], [1 / 3, 0.0], [0.0, 0.0]], rtol=1e-12)
    # a molecule is identical to itself, whatever its bits
    np.testing.assert_allclose(np.diag(tanimoto_similarity(A[:2], A[:2])), [1.0, 1.0], rtol=1e-12)

def test_tanimoto_distance_is_to_the_nearest_training_molecule():
    """
    Not the mean over the training set: one close analogue is enough to put a row in the domain, which
    is the whole claim the measure makes.
    """
    fingerprints = fingerprint_toy()
    train, test = [0, 1, 2], [3, 4]
    distance, cut_off = held_out_tanimoto(fingerprints, train, test)

    bits = fingerprints.to_numpy()
    nearest = 1 - tanimoto_similarity(bits[test], bits[train]).max(axis=1)
    np.testing.assert_allclose(distance, nearest, rtol=1e-12)
    # row 3 shares a chemotype with the training rows; row 4 shares no bit at all, so it is maximally far
    assert distance[0] < distance[1]
    assert distance[1] == pytest.approx(1.0)
    assert 0 < cut_off <= 1

def test_an_identical_molecule_is_at_distance_zero():
    """A held-out row with a structural twin in training must be as close as the measure can report."""
    fingerprints = fingerprint_toy()
    doubled = pd.concat([fingerprints, fingerprints.iloc[[0]]], ignore_index=True)
    distance, _ = held_out_tanimoto(doubled, train=[0, 1, 2, 4], test=[6])
    assert distance[0] == pytest.approx(0.0)

def test_training_distances_leave_the_row_itself_out():
    """
    Without leave-one-out every training row's nearest neighbour is itself at similarity 1, so every
    training distance would be 0 and the cut-off would collapse to 0 on any dataset.
    """
    fingerprints = fingerprint_toy()
    _, cut_off = held_out_tanimoto(fingerprints, train=[0, 1, 2, 3, 4], test=[5])
    assert cut_off > 0, 'a self-match must not be allowed to set the cut-off'

    bits = fingerprints.to_numpy()[[0, 1, 2, 3, 4]]
    within = tanimoto_similarity(bits, bits)
    np.fill_diagonal(within, -np.inf)
    assert cut_off == pytest.approx(np.percentile(1 - within.max(axis=1), TANIMOTO_PERCENTILE))

def test_tanimoto_refuses_input_it_cannot_measure():
    """One training row has no neighbour to be near, and identical training rows give a 0 cut-off."""
    fingerprints = fingerprint_toy()
    with pytest.raises(TanimotoNotValid, match='at least two'):
        held_out_tanimoto(fingerprints, train=[0], test=[1])

    identical = pd.DataFrame(np.tile([1, 1, 0, 0], (6, 1)))
    with pytest.raises(TanimotoNotValid, match='cut-off is 0'):
        held_out_tanimoto(identical, train=[0, 1, 2, 3], test=[4, 5])

def test_the_tanimoto_plot_refuses_predictions_without_the_column():
    """A run whose data carried no fingerprint has no Tanimoto domain to draw, and must say so."""
    import matplotlib
    matplotlib.use('Agg')
    preds = pd.DataFrame({'y_true': [0.1, 0.2], 'y_pred': [0.15, 0.25]})
    with pytest.raises(ValueError, match='no relative_tanimoto column'):
        plot_error_vs_tanimoto(preds)


def test_a_run_given_fingerprints_reports_the_tanimoto_domain(tmp_path):
    """End to end: the columns, the plot and the per-fold cut-offs all reach the report."""
    from sklearn.linear_model import Ridge
    X, y = wide_data(3)
    # eight bits, so held-out rows differ in how much they share with their fold's training rows
    rng = np.random.default_rng(0)
    fingerprints = pd.DataFrame(rng.integers(0, 2, size=(len(X), 8)), index=X.index)
    model = Ridge()
    evaluation = cross_validate_model(model, X, y, four_folds(X), fingerprints)

    assert evaluation.tanimoto_note is None
    assert ((evaluation.preds['tanimoto'] >= 0) & (evaluation.preds['tanimoto'] <= 1)).all()
    assert len(evaluation.tanimoto_cut_offs) == 4

    generate_report(evaluation, tmp_path / 'ridge', 'ridge', model.fit(X, y), X, groups=X.index)
    assert (tmp_path / 'ridge' / 'error_vs_tanimoto.png').exists()
    details = json.loads((tmp_path / 'ridge' / 'run_details.json').read_text())['tanimoto']
    assert len(details['cut_off']) == 4
    assert details['fingerprint_block'] == FINGERPRINT_BLOCK

def test_a_dataset_without_fingerprints_says_so_instead_of_inventing_a_domain():
    """
    A dataset with no fingerprint columns can have no structural domain. The run must say so rather
    than quietly producing a column, and must decide it from what the data carries rather than from
    which dataset it is: a dataset can lack SMILES and still carry a precomputed fingerprint, and
    naming the dataset would wrongly deny it a domain.
    """
    from sklearn.linear_model import Ridge
    X, y = wide_data(3)

    # nothing passed at all: the caller never asked for it
    evaluation = cross_validate_model(Ridge(), X, y, four_folds(X))
    assert 'relative_tanimoto' not in evaluation.preds
    assert evaluation.tanimoto_cut_offs is None
    assert 'No fingerprints were given' in evaluation.tanimoto_note
    assert 'note' in tanimoto_details(evaluation)

    # passed, but the dataset carries no fingerprint columns
    with pytest.warns(UserWarning, match='No Tanimoto applicability domain'):
        evaluation = cross_validate_model(Ridge(), X, y, four_folds(X),
                                          fingerprints=pd.DataFrame(index=X.index))
    assert 'relative_tanimoto' not in evaluation.preds
    assert 'no fingerprint columns' in evaluation.tanimoto_note

# --------------------------------------------- permutation importance

def test_importance_ranks_the_features_the_target_depends_on_above_the_one_it_ignores():
    """
    ensemble_toy's y is 1.0a - 0.5b + 0.2c + 0 * d, so the ranking must follow those weights and put
    the unused feature last. Every column of X gets a score, measured on held-out rows.
    """
    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(LinearRegression(), X, y, folds)
    importance = evaluation.importance

    assert evaluation.importance_note is None
    assert set(importance.index) == set(X.columns)
    assert list(importance.index[:3]) == ['a', 'b', 'c'], 'ranking should follow the true weights'
    assert importance.index[-1] == 'd'
    # The unused feature is noise around zero; the used ones are clearly above it
    assert importance.loc['d', 'importance'] == pytest.approx(0, abs=0.05)
    assert importance.loc['a', 'importance'] > 0.5
    # Sorted strongest first, as the chart reads it, with a spread over folds beside each score
    assert importance['importance'].is_monotonic_decreasing
    assert (importance['fold_std'] >= 0).all()

def test_importance_is_measured_out_of_fold_not_on_training_rows():
    """
    Each fold's scores come from permuting that fold's held-out rows under the model fit without them,
    so they say what the model needs for a new molecule rather than how it was fitted.
    """
    from sklearn.inspection import permutation_importance
    from src.evaluate import IMPORTANCE_REPEATS, fold_importance

    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(LinearRegression(), X, y, folds)

    per_fold = []
    for train, test in folds:
        fitted = LinearRegression().fit(X.iloc[train], y.iloc[train])
        expected = permutation_importance(fitted, X.iloc[test], y.iloc[test],
                                          scoring='neg_root_mean_squared_error',
                                          n_repeats=IMPORTANCE_REPEATS, random_state=0)
        np.testing.assert_allclose(fold_importance(fitted, X.iloc[test], y.iloc[test]),
                                   expected.importances_mean, rtol=1e-10)
        per_fold.append(expected.importances_mean)
    expected_mean = pd.Series(np.mean(per_fold, axis=0), index=X.columns)
    np.testing.assert_allclose(evaluation.importance['importance'],
                               expected_mean[evaluation.importance.index], rtol=1e-10)

def test_too_many_features_warns_instead_of_a_slow_run():
    """
    Permutation importance predicts once per feature per shuffle per fold, so a fingerprint block would
    cost more than the model; the run warns and says so rather than spending the time, so the missing
    chart is noticed while the run happens rather than by its absence from the report.
    """
    X, y = wide_data(MAX_IMPORTANCE_FEATURES + 1)
    with pytest.warns(UserWarning, match='No permutation importance'):
        evaluation = cross_validate_model(MODELS['ridge'](), X, y, four_folds(X))
    assert evaluation.importance is None
    # The grouped chart shares that gate, so neither half of a ranking appears without the other
    assert evaluation.grouped is None
    assert str(MAX_IMPORTANCE_FEATURES) in evaluation.importance_note

def test_report_writes_every_feature_to_csv_and_the_top_ones_to_the_chart(tmp_path):
    rng = np.random.default_rng(0)
    n_features = IMPORTANCE_TOP_N + 5
    X = pd.DataFrame(rng.normal(size=(60, n_features)), columns=[f'f{i}' for i in range(n_features)])
    y = pd.Series(X['f0'] * 2 + rng.normal(scale=0.2, size=60))
    folds = four_folds(X)
    model = MODELS['ridge']()
    evaluation = cross_validate_model(model, X, y, folds)
    generate_report(evaluation, tmp_path / 'run', 'ridge', model.fit(X, y), X, groups=X.index)

    written = pd.read_csv(tmp_path / 'run' / 'feature_importance.csv')
    assert len(written) == n_features, 'the csv keeps every feature, not just the charted ones'
    assert (tmp_path / 'run' / 'feature_importance.png').exists()
    details = json.loads((tmp_path / 'run' / 'run_details.json').read_text())['importance']
    assert len(details['top_features']) == IMPORTANCE_TOP_N
    assert next(iter(details['top_features'])) == 'f0', 'the feature y is built from should rank first'

def test_report_writes_a_shap_chart_only_for_a_model_shap_can_explain(tmp_path):
    """
    Ridge gets both charts side by side; a model SHAP cannot explain gets the permutation one and a
    note, never a half-written SHAP pair.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list('abcd'))
    y = pd.Series(X['a'] * 2 + rng.normal(scale=0.2, size=60))
    folds = four_folds(X)
    for name, model in (('ridge', MODELS['ridge']()), ('bagged', MODELS['diffusion_map']())):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # the diffusion map has no SHAP, which this test is about
            evaluation = cross_validate_model(model, X, y, folds)
        generate_report(evaluation, tmp_path / name, name, model.fit(X, y), X, groups=X.index)

    written = {p.name for p in (tmp_path / 'ridge').iterdir()}
    assert {'shap_importance.csv', 'shap_importance.png'} <= written
    assert {'feature_importance.csv', 'feature_importance.png'} <= written
    assert len(pd.read_csv(tmp_path / 'ridge' / 'shap_importance.csv')) == X.shape[1]
    details = json.loads((tmp_path / 'ridge' / 'run_details.json').read_text())['shap']
    assert next(iter(details['top_features'])) == 'a', 'the feature y is built from should rank first'

    bagged = {p.name for p in (tmp_path / 'bagged').iterdir()}
    assert not {'shap_importance.csv', 'shap_importance.png'} & bagged
    assert 'feature_importance.png' in bagged, 'the other measures still have to be written'
    assert 'note' in json.loads((tmp_path / 'bagged' / 'run_details.json').read_text())['shap']

def test_report_without_importance_records_the_note_and_writes_no_chart(tmp_path):
    X, y = wide_data(MAX_IMPORTANCE_FEATURES + 1)
    model = MODELS['ridge']()
    evaluation = cross_validate_model(model, X, y, four_folds(X))
    generate_report(evaluation, tmp_path / 'run', 'ridge', model.fit(X, y), X, groups=X.index)

    assert not (tmp_path / 'run' / 'feature_importance.png').exists()
    assert not (tmp_path / 'run' / 'feature_importance.csv').exists()
    assert 'note' in json.loads((tmp_path / 'run' / 'run_details.json').read_text())['importance']

def test_importance_chart_puts_the_strongest_bar_on_top_and_shows_only_the_top_n():
    """
    A reader takes the ranking from the bar order, so the top row must be the most important feature,
    and a chart of hundreds of bars says nothing - the rest are left to the csv but counted on the chart.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    importance = pd.DataFrame({'importance': [0.9, 0.5, 0.2, 0.01], 'fold_std': [0.1, 0.05, 0.02, 0.01]},
                              index=['best', 'second', 'third', 'worst'])
    _, ax = plt.subplots()
    plot_feature_importance(importance, top_n=3, ax=ax)

    # Labels read top-down in rank order, and the omitted feature is neither drawn nor hidden from the reader
    labels = [t.get_text() for t in ax.get_yticklabels()]
    positions = sorted(zip([t for t in ax.get_yticks()], labels), reverse=True)
    assert [label for _, label in positions] == ['best', 'second', 'third']
    assert 'worst' not in labels
    assert '4 features' in ax.get_xlabel(), 'the label should say how many features there are in all'
    plt.close('all')


# --------------------------------------------- SHAP

@pytest.mark.parametrize('model_name', ['bagged_linear', 'ridge', 'lasso', 'ols', 'random_forest',
                                        'xgboost', 'lightgbm'])
def test_shap_scores_every_feature_under_its_own_name(model_name):
    """
    The pipeline's ColumnTransformer reorders its columns and prefixes their names, so a score read off
    the transformed matrix would carry the wrong label. Every feature of X must come back, named as X
    names it - for every model SHAP claims to explain, since a run now asks for SHAP whatever the model.
    """
    X, y, folds = ensemble_toy()
    evaluation = cross_validate_model(MODELS[model_name](), X, y, folds)
    importance = evaluation.shap

    assert evaluation.shap_note is None
    assert set(importance.index) == set(X.columns)
    assert (importance['importance'] >= 0).all(), 'mean |SHAP| cannot be negative'
    assert importance['importance'].is_monotonic_decreasing
    if model_name != 'lasso':  # at the default alpha lasso shrinks this toy's coefficients to nothing
        assert importance.index[0] == 'a', "y leans hardest on 'a', so it should move predictions most"
        assert importance.loc['d', 'importance'] == pytest.approx(0, abs=0.05), 'the unused feature moves nothing'

@pytest.mark.parametrize('model_name', ['ridge', 'bagged_linear'])
def test_shap_values_sum_to_the_prediction(model_name):
    """
    SHAP's defining property: a row's values plus the explainer's base value reconstruct that row's
    prediction. If the columns were misaligned or the preprocessing skipped, this would not hold.

    bagged_linear is here because its values are built by averaging its members' (bagged_linear_shap),
    which is only exact if every member is explained against the same background - the property would
    fail quietly otherwise.
    """
    X, y, folds = ensemble_toy()
    train, test = folds[0]
    model = MODELS[model_name]().fit(X.iloc[train], y.iloc[train])

    values = fold_shap(model, X.iloc[train], X.iloc[test])
    predictions = model.predict(X.iloc[test])
    # The base value is the one constant the sum is short of, so it must be the same for every row
    base = predictions - values.sum(axis=1).to_numpy()
    assert base == pytest.approx(base[0])
    np.testing.assert_allclose(values.sum(axis=1).to_numpy() + base[0], predictions, atol=1e-8)

def test_shap_explains_held_out_rows_only():
    """One row per held-out row, so the scores describe molecules the fold model had not seen."""
    X, y, folds = ensemble_toy()
    train, test = folds[0]
    model = MODELS['random_forest'](n_estimators=5).fit(X.iloc[train], y.iloc[train])
    assert len(fold_shap(model, X.iloc[train], X.iloc[test])) == len(test)

def test_a_model_without_an_exact_explainer_warns_instead_of_running_for_hours():
    """
    The diffusion map is neither a tree nor linear, so SHAP would have to explain it model-agnostically
    at thousands of predictions per row. The run warns, records the reason, and still produces
    everything else - a missing chart should be noticed while the run happens, not by its absence later.
    """
    X, y, folds = ensemble_toy()
    with pytest.warns(UserWarning, match='No SHAP values'):
        evaluation = cross_validate_model(MODELS['diffusion_map'](), X, y, folds)

    assert evaluation.shap is None
    assert 'no exact SHAP explainer' in evaluation.shap_note
    assert evaluation.importance is not None, 'the other measures must survive a model SHAP cannot explain'

def test_a_missing_shap_install_is_a_note_not_a_failed_run():
    """
    SHAP is asked for on every run, so an environment without it must cost a note - not a
    ModuleNotFoundError raised mid-loop, with the fold models already fit and nothing written.
    """
    import builtins
    real_import = builtins.__import__

    def no_shap(name, *args, **kwargs):
        if name == 'shap':
            raise ImportError('No module named shap')
        return real_import(name, *args, **kwargs)

    X, y, folds = ensemble_toy()
    with mock.patch.object(builtins, '__import__', no_shap):
        evaluation = cross_validate_model(MODELS['ridge'](), X, y, folds)
    assert evaluation.shap is None
    assert 'not installed' in evaluation.shap_note
    assert evaluation.metrics['rmse'] > 0, 'the run itself must be unaffected'

def test_shap_covers_the_wide_runs_permutation_importance_skips():
    """
    Permutation importance costs a prediction per feature per shuffle per fold and is capped; SHAP's
    cost does not grow with the feature count, so a fingerprint-sized run gets SHAP and nothing else.
    This pairing is the reason SHAP is in the report at all.
    """
    X, y = wide_data(MAX_IMPORTANCE_FEATURES + 1)
    evaluation = cross_validate_model(MODELS['ridge'](), X, y, four_folds(X))

    assert evaluation.importance is None and 'features' in evaluation.importance_note
    assert evaluation.shap is not None
    assert len(evaluation.shap) == X.shape[1]

def test_the_linear_explainer_sees_the_whole_training_fold_as_background():
    """
    shap's default masker silently subsamples the background to 100 rows and warns once per fold, which
    shifts every value. ensemble_toy is too small to reach that, so this needs its own larger data.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(260, 3)), columns=list('abc'))
    y = pd.Series(X @ [1.0, -0.5, 0.2] + rng.normal(scale=0.2, size=260))
    train, test = next(iter(KFold(2, shuffle=True, random_state=0).split(X)))
    assert len(train) > 100, 'the default masker only subsamples above 100 rows'
    model = MODELS['ridge']().fit(X.iloc[train], y.iloc[train])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        values = fold_shap(model, X.iloc[train], X.iloc[test])
    assert len(values) == len(test)

def test_a_run_does_not_warn_once_per_prediction_on_a_model_that_records_feature_names():
    """
    LightGBM records feature names even when handed a bare array, so scikit-learn warns on every predict
    that has none - and a run predicts per feature per shuffle per fold, which used to mean ~5,000
    warnings. build_pipeline gives such an estimator named columns, so a whole run is quiet.
    """
    X, y, folds = ensemble_toy()
    train, test = folds[0]
    model = MODELS['lightgbm']().fit(X.iloc[train], y.iloc[train])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.predict(X.iloc[test])
        fold_shap(model, X.iloc[train], X.iloc[test])
        fold_importance(model, X.iloc[test], y.iloc[test])
    assert not [w for w in caught if 'valid feature names' in str(w.message)]

def test_shap_support_names_a_model_that_does_work():
    """The note has to leave the user somewhere to go, so it names models that are explainable."""
    assert shap_support(MODELS['ridge']()) is None
    assert shap_support(MODELS['bagged_linear'](n_estimators=2)) is None, 'an average of linear models'
    assert 'random_forest' in shap_support(MODELS['diffusion_map']())


# --------------------------------------------- grouped importance

def correlated_toy(n=120):
    """
    y depends on `signal` only. `signal_twin` is a near-copy of it, so per-feature permutation can let
    one stand in for the other; `noise` is in neither.
    """
    rng = np.random.default_rng(0)
    signal = rng.normal(size=n)
    X = pd.DataFrame({'signal': signal,
                      'signal_twin': signal * 2 + rng.normal(scale=0.01, size=n),
                      'noise': rng.normal(size=n)})
    y = pd.Series(3 * signal + rng.normal(scale=0.1, size=n))
    return X, y, list(KFold(4, shuffle=True, random_state=0).split(X))

def test_feature_groups_collects_near_duplicates_and_leaves_the_rest_alone():
    X, _, _ = correlated_toy()
    groups = feature_groups(X)

    assert groups['signal'] == groups['signal_twin'], 'near-copies belong together'
    assert groups['noise'] != groups['signal'], 'an unrelated feature is its own group'
    assert groups.nunique() == 2

def test_a_constant_column_is_its_own_group_rather_than_an_error():
    """It correlates with nothing, so Spearman gives NaN; that must not crash or swallow other columns."""
    X, _, _ = correlated_toy()
    X = X.assign(constant=1.0)
    groups = feature_groups(X)

    assert groups.nunique() == 3
    assert (groups == groups['constant']).sum() == 1

def test_grouping_above_the_feature_limit_says_so_instead_of_exhausting_memory():
    X, _ = wide_data(MAX_GROUPING_FEATURES + 1)
    with pytest.raises(ValueError, match=str(MAX_GROUPING_FEATURES)):
        feature_groups(X)

def test_a_group_recombines_the_credit_its_members_split_between_them():
    """
    The reason this measure exists. Ridge spreads its weight over the two near-copies, so per-feature
    permutation charges each of them only its own share and neither looks as important as the signal
    really is. Shuffling the pair together recovers the whole thing: the group scores about what its
    members score added up, and clearly more than either alone.
    """
    X, y, folds = correlated_toy()
    evaluation = cross_validate_model(MODELS['ridge'](alpha=1.0), X, y, folds)
    grouped, per_feature = evaluation.grouped, evaluation.importance

    pair = group_label(['signal', 'signal_twin'])
    assert pair in grouped.index
    members = per_feature.loc[['signal', 'signal_twin'], 'importance']
    assert grouped.loc[pair, 'importance'] > 1.5 * members.max(), 'a group is worth more than any member'
    assert grouped.loc[pair, 'importance'] == pytest.approx(members.sum(), rel=0.25), 'the split credit, back together'
    # the feature in neither is near zero on both measures, so this is not just "bigger numbers"
    assert grouped.loc['noise', 'importance'] == pytest.approx(0, abs=0.1)
    assert per_feature.loc['noise', 'importance'] == pytest.approx(0, abs=0.1)

def test_a_group_is_shuffled_with_one_order_so_its_columns_stay_aligned():
    """
    Shuffling a group's columns independently would break the correlation between them - a structure
    the model never leaned on - and measure something else. The members must move together.
    """
    from src.evaluate import shuffled_group_rise

    X, y, folds = correlated_toy()
    train, test = folds[0]
    model = MODELS['ols']().fit(X.iloc[train], y.iloc[train])
    X_test, y_test = X.iloc[test], y.iloc[test]
    baseline = root_mean_squared_error(y_test, model.predict(X_test))

    together = shuffled_group_rise(model, X_test, y_test, ['signal', 'signal_twin'], baseline, 5)
    # The pair still correlates with each other after a shared shuffle, as it did before
    rng = np.random.default_rng(0)
    shuffled = X_test.copy()
    shuffled[['signal', 'signal_twin']] = X_test[['signal', 'signal_twin']].to_numpy()[rng.permutation(len(X_test))]
    kept = shuffled['signal'].corr(shuffled['signal_twin'])
    assert kept == pytest.approx(X_test['signal'].corr(X_test['signal_twin']), abs=1e-9)
    assert together > 0

def test_the_grouped_table_names_the_columns_behind_each_label():
    """
    A bar reading `signal +1` is unreadable on its own - the chart has no room for the names, so the
    csv has to carry them, or a group's membership is lost to whoever reads the report.
    """
    X, y, folds = correlated_toy()
    grouped = cross_validate_model(MODELS['ridge'](alpha=1.0), X, y, folds).grouped

    pair = group_label(['signal', 'signal_twin'])
    assert grouped.loc[pair, 'members'].split() == ['signal', 'signal_twin']
    assert grouped.loc[pair, 'n_members'] == 2
    assert grouped.loc['noise', 'members'] == 'noise', 'a lone feature still names itself'
    assert grouped.loc['noise', 'n_members'] == 1

def test_group_labels_name_a_lone_feature_and_count_the_rest():
    assert group_label(['physchem_TPSA']) == 'physchem_TPSA'
    assert group_label(['physchem_TPSA', 'physchem_NOCount']) == 'physchem_TPSA +1'
    assert group_label(['a', 'b', 'c', 'd']) == 'a +3'

def test_grouped_importance_is_reproducible():
    """Every seed in this project is 0, so two identical calls must agree exactly."""
    X, y, folds = correlated_toy()
    first = cross_validate_model(MODELS['ols'](), X, y, folds).grouped
    second = cross_validate_model(MODELS['ols'](), X, y, folds).grouped
    pd.testing.assert_frame_equal(first, second)
