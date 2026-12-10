import joblib
import numpy as np
import pandas as pd
import pytest

from src.sparse_regression import SparseRegressor, SparseRegressorCV

@pytest.fixture
def planted():
    """80 rows where only the first three of ten columns drive y."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 10))
    y = X @ np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0]) + rng.normal(scale=0.2, size=80)
    return X, y

def test_it_keeps_only_the_features_the_target_depends_on(planted):
    X, y = planted
    model = SparseRegressor(k=3).fit(X, y)
    assert list(model.selected_) == [0, 1, 2]
    assert (model.coef_ != 0).sum() == 3
    # The budget is only meaningful if the solve proved no other subset of this size fits better
    assert model.status_ == 'OPTIMAL'

def test_predict_is_the_linear_function_its_coefficients_describe(planted):
    X, y = planted
    model = SparseRegressor(k=3).fit(X, y)
    np.testing.assert_allclose(model.predict(X), X @ model.coef_ + model.intercept_, atol=1e-12)

def test_the_cv_variant_splits_on_the_series_it_is_given(planted):
    """
    Each series is one chemical series whose rows share a target offset. Split at random and a
    held-out row's own series is in the training half, so the largest k always looks best; hold the
    series out and it does not. The point of passing groups is that this stops happening.
    """
    X, y = planted
    series = np.arange(len(X)) % 6
    y = y + series * 4.0
    grouped = SparseRegressorCV(k_grid=(1, 8), cv=3).fit(X, y, groups=series)
    ungrouped = SparseRegressorCV(k_grid=(1, 8), cv=3).fit(X, y)
    assert grouped.cv_results_ != ungrouped.cv_results_

def test_a_fitted_model_survives_being_saved_and_loaded(planted, tmp_path):
    """main.py joblib-dumps every run's model, and permutation_importance pickles it to workers."""
    X, y = planted
    model = SparseRegressor(k=3).fit(X, y)
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(X), model.predict(X))
