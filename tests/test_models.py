"""
Every registered model builds, fits and predicts on a small frame shaped like the real features:
continuous descriptors (one with a missing value) next to binary fingerprint bits.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.models import MODELS, DiffusionMap, with_pca

def toy_data():
    rng = np.random.default_rng(0)
    # Named as the project names features, so a model that selects columns by name (minimal) sees
    # the same spellings here as on real data. Column TYPES are still decided from the values.
    X = pd.DataFrame({'physchem_MolLogP': rng.normal(2, 1, 40),
                      'physchem_TPSA': rng.normal(80, 20, 40),
                      'physchem_MolWt': rng.uniform(250, 600, 40),
                      'ecfp4_0': rng.integers(0, 2, 40), 'ecfp4_1': rng.integers(0, 2, 40)})
    X.loc[3, 'physchem_TPSA'] = np.nan
    y = pd.Series(0.5 * X['physchem_MolLogP'] - 0.01 * X['physchem_TPSA'].fillna(80)
                  + X['ecfp4_0'], name='y')
    return X, y

@pytest.mark.parametrize('name', sorted(MODELS))
def test_model_fits_and_is_reproducible(name):
    X, y = toy_data()
    first = MODELS[name]().fit(X, y).predict(X)
    second = MODELS[name]().fit(X, y).predict(X)
    assert len(first) == len(X)
    assert np.isfinite(first).all()
    # Not exact equality: parallel random forests sum tree predictions in thread order, so the last bit can vary
    np.testing.assert_allclose(first, second, rtol=1e-12)

def test_ridge_regularizes_harder_than_the_library_default():
    """
    alpha is 1000, not scikit-learn's 1.0. With thousands of fingerprint columns and a few hundred rows
    the library default barely regularizes; this is a deliberate deviation, so pin it.
    """
    assert MODELS['ridge']()[-1].alpha == 1000.0

@pytest.mark.parametrize('name, param, value', [('ridge', 'alpha', 10.0), ('random_forest', 'n_estimators', 7),
                                                ('xgboost', 'max_depth', 2),
                                                ('gaussian_process', 'max_iters', 50),
                                                ('diffusion_map', 'n_components', 3),
                                                ('sparse_regression', 'k', 3)])
def test_params_reach_the_estimator(name, param, value):
    estimator = MODELS[name](**{param: value})[-1]
    assert estimator.get_params()[param] == value

def test_gaussian_process_uses_an_rbf_plus_linear_kernel():
    """
    The kernel is RBF + Linear, so the fit is non-linear but degrades to a linear one. Pin it: it is
    the whole reason to prefer this over sklearn's default GP.
    """
    X, y = toy_data()
    kernel = MODELS['gaussian_process'](max_iters=10).fit(X, y)[-1].model_.kern
    assert [type(part).__name__ for part in kernel.parts] == ['RBF', 'Linear']

def test_diffusion_map_extends_training_coordinates_unchanged():
    """
    The Nystrom extension satisfies P psi = lambda psi, so transform must return a training row to
    exactly where fit put it. A sign, scaling or normalization slip in the extension would show here
    and nowhere else.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5))
    embedding = DiffusionMap(n_components=4).fit(X)
    fitted = embedding.eigenvectors_ * embedding.eigenvalues_ ** embedding.t
    np.testing.assert_allclose(embedding.transform(X), fitted, atol=1e-10)

def test_diffusion_map_extends_to_rows_far_from_the_training_data():
    """
    A row far from every training molecule underflows the Gaussian kernel to zeros, which a plain
    row normalization turns into NaN. The internal data hits this; the coordinates must stay finite.
    """
    rng = np.random.default_rng(0)
    embedding = DiffusionMap(n_components=4).fit(rng.normal(size=(30, 5)))
    assert np.isfinite(embedding.transform(np.full((2, 5), 1e3))).all()

def test_with_pca_reduces_the_features_the_estimator_sees():
    """
    PCA goes between the preprocessing and the estimator, so the estimator sees n_components inputs
    and the reduction is refit per fold rather than on the whole dataset. None leaves the model alone.
    """
    X, y = toy_data()
    reduced = with_pca(MODELS['ridge'](), 2).fit(X, y)
    assert reduced[-2].n_components == 2
    assert reduced[-1].coef_.shape == (2,)
    assert np.isfinite(reduced.predict(X)).all()
    assert with_pca(MODELS['ridge'](), None)[-1].__class__.__name__ == 'Ridge'

def test_random_forest_decorrelates_its_trees():
    """
    The descriptors largely restate one another, so a forest offered all of them at every split
    builds correlated trees and averaging buys little. Defaults chosen over ten CV fold seeds.
    """
    forest = MODELS['random_forest']()[-1]
    assert forest.max_features == 'sqrt'
    assert forest.n_estimators == 500
    # and the caller can still override them
    assert MODELS['random_forest'](max_features=0.3)[-1].max_features == 0.3

def test_lightgbm_gets_named_columns_so_it_stops_warning_on_every_predict():
    """
    LightGBM keeps the feature names it invents when fitted on a bare array, which makes scikit-learn
    warn on every later predict - thousands of times over a run. It gets named columns; nothing else
    needs them.
    """
    from sklearn.linear_model import Ridge
    from lightgbm import LGBMRegressor
    from src.models import build_pipeline

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20, 3)), columns=['a', 'b', 'c'])
    y = pd.Series(rng.normal(size=20))
    named = build_pipeline(LGBMRegressor(verbose=-1)).fit(X, y)
    plain = build_pipeline(Ridge()).fit(X, y)

    assert isinstance(named[:-1].transform(X), pd.DataFrame)
    assert not isinstance(plain[:-1].transform(X), pd.DataFrame)
    # the names it reports are then the real ones, not Column_0, Column_1, ...
    assert list(named[-1].feature_names_in_) == list(named[:-1].get_feature_names_out())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        named.predict(X)
    assert not [w for w in caught if 'valid feature names' in str(w.message)]

def test_lightgbm_fits_on_columns_whose_names_it_rejects():
    """
    LightGBM refuses a feature name holding " , : [ ] { } - which a measurement condition carrying a
    unit does - and fails the fit outright. Only the names it is given are rewritten.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20, 2)), columns=['dose [mg/kg]', 'ratio:1'])
    y = pd.Series(rng.normal(size=20))
    fitted = MODELS['lightgbm']().fit(X, y)

    assert list(X.columns) == ['dose [mg/kg]', 'ratio:1']
    assert list(fitted[-1].feature_names_in_) == list(fitted[:-1].get_feature_names_out())
