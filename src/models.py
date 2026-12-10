import re
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.columns import canonical_feature_name
from src.sparse_regression import SparseRegressor, SparseRegressorCV

class GPyRegressor(RegressorMixin, BaseEstimator):
    """
    GPy Gaussian process regression with an RBF + Linear kernel, so the fit is smooth and non-linear
    but falls back to a linear one where the data supports nothing more.

    The kernel's hyperparameters and the noise are fitted by maximizing the marginal likelihood.
    normalizer=True standardizes y inside the model, which is also what supplies the offset the
    Linear kernel has no bias term of its own for.

    ard is False, one lengthscale shared by every feature: a default run has 198 features and ~430
    training rows, too few to fit a lengthscale apiece. restarts is 0, so the fit starts from GPy's
    fixed initial hyperparameters and is reproducible; above 0 it optimizes that many more times from
    random starts, seeded at 0.
    """

    def __init__(self, ard: bool = False, max_iters: int = 1000, restarts: int = 0):
        self.ard = ard
        self.max_iters = max_iters
        self.restarts = restarts

    def fit(self, X, y):
        # Imported here, not at the top, so every other model still runs in an environment without
        # GPy - the same reason src/prep_data.py imports load_internal only when it is asked for
        import GPy

        X = np.asarray(X, dtype=float)
        # GPy wants the target as a column, not a 1-D array
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        kernel = GPy.kern.RBF(X.shape[1], ARD=self.ard) + GPy.kern.Linear(X.shape[1], ARD=self.ard)
        self.model_ = GPy.models.GPRegression(X, y, kernel, normalizer=True)
        if self.restarts:
            # optimize_restarts perturbs the hyperparameters through numpy's global generator
            np.random.seed(0)
            self.model_.optimize_restarts(self.restarts, max_iters=self.max_iters, verbose=False, robust=True)
        else:
            self.model_.optimize(max_iters=self.max_iters, messages=False)
        return self

    def predict(self, X, return_std: bool = False):
        """
        Posterior mean for every row of X, or (mean, standard deviation) with return_std, as sklearn's
        own GaussianProcessRegressor does. Nothing in the pipeline reads the standard deviation; it is
        there for callers that want it.
        """
        mean, variance = self.model_.predict(np.asarray(X, dtype=float))
        if not return_std:
            return mean.ravel()
        # The posterior variance cannot be negative in exact arithmetic; clip the rounding that is
        return mean.ravel(), np.sqrt(np.clip(variance.ravel(), 0, None))

class DiffusionMap(TransformerMixin, BaseEstimator):
    """
    Coifman-Lafon diffusion maps: embeds the rows in the coordinates of a random walk over a Gaussian
    kernel, which follows the shape of the data rather than its directions of largest variance.

    epsilon, the kernel width, defaults to the median squared distance between training rows. alpha is
    the anisotropic normalization: 1 divides the sampling density out, which matters here because each
    source paper contributes its own cluster of close analogues. t is the diffusion time, which scales
    each coordinate by its eigenvalue to that power.

    transform extends the embedding to rows the fit never saw, and returns a training row's own
    coordinates unchanged.
    """

    def __init__(self, n_components: int = 20, epsilon: float | None = None, alpha: float = 1.0, t: int = 1):
        self.n_components = n_components
        self.epsilon = epsilon
        self.alpha = alpha
        self.t = t

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.n_components >= len(X):
            raise ValueError(f'n_components={self.n_components} needs more than {len(X)} rows: the leading '
                             f'eigenvector is the trivial constant one, leaving at most {len(X) - 1} coordinates')
        if self.epsilon is not None and self.epsilon <= 0:
            raise ValueError(f'epsilon is the kernel width and must be positive, not {self.epsilon}; '
                             'pass None to take it from the median distance between training rows')
        distances = pdist(X, 'sqeuclidean')
        if self.epsilon is None and not (distances > 0).any():
            raise ValueError('Every training row is identical, so there is no distance to take the kernel width '
                             'from; pass epsilon explicitly')
        self.epsilon_ = float(np.median(distances[distances > 0])) if self.epsilon is None else float(self.epsilon)

        kernel = np.exp(-squareform(distances) / self.epsilon_)
        # Each training row's kernel density, already raised to alpha. transform needs this one, not the
        # density of the rows it is handed
        self.density_ = kernel.sum(axis=1) ** self.alpha
        markov = kernel / np.outer(self.density_, self.density_)
        degree = markov.sum(axis=1)
        # The row-normalized walk is not symmetric, but this conjugate of it is and has the same
        # eigenvalues, so eigh can decompose it
        values, vectors = eigh(markov / np.sqrt(np.outer(degree, degree)))
        # eigh ascends; the leading eigenvector is the constant one every row shares, which says nothing
        values, vectors = values[::-1][1:], vectors[:, ::-1][:, 1:]

        # transform divides by the eigenvalue, so one at the noise floor would blow the extension up
        usable = int((values > 1e-12).sum())
        if usable < self.n_components:
            warnings.warn(f'Only {usable} of the {self.n_components} diffusion coordinates asked for have a '
                          'usable eigenvalue, so the embedding has that many; widen epsilon or ask for fewer')
        kept = min(self.n_components, usable)
        self.eigenvalues_ = values[:kept]
        self.eigenvectors_ = vectors[:, :kept] / np.sqrt(degree)[:, None]
        self.training_ = X
        return self

    def transform(self, X):
        squared = cdist(np.asarray(X, dtype=float), self.training_, 'sqeuclidean')
        # Measure each row from its nearest training row before exponentiating: a row far from all of
        # them underflows to zeros otherwise, and the normalization below then divides 0 by 0. Scaling
        # one row of the kernel by a constant cancels in that normalization, so nothing else moves -
        # and for a training row the shift is 0, which is what keeps the extension exact
        kernel = np.exp(-(squared - squared.min(axis=1, keepdims=True)) / self.epsilon_)
        markov = kernel / np.outer(kernel.sum(axis=1) ** self.alpha, self.density_)
        markov = markov / markov.sum(axis=1, keepdims=True)
        # Nystrom: the eigenvectors satisfy P psi = lambda psi, so this extends psi to rows the fit never
        # saw - and leaves a training row exactly where fit put it
        return (markov @ self.eigenvectors_ / self.eigenvalues_) * self.eigenvalues_ ** self.t

class DiffusionMapRegressor(RegressorMixin, BaseEstimator):
    """
    Ridge regression on diffusion-map coordinates: a non-linear embedding of the features, then a
    linear model on the handful of coordinates it produces.

    The two are one estimator so that the embedding is only ever fitted on the rows the regression
    trains on. Takes DiffusionMap's parameters, plus ridge_alpha for the regression.

    ridge_alpha defaults to 0.1 rather than scikit-learn's 1.0: the coordinates are already scaled by
    eigenvalues well below 1, so the library default penalizes them far harder than it would unit-scale
    features. These defaults come from a scaffold-CV sweep on the public data, which is the same
    cross-validation a run then reports, so read them as sensible rather than as independently validated.
    """

    def __init__(self, n_components: int = 20, epsilon: float | None = None, alpha: float = 1.0,
                 t: int = 1, ridge_alpha: float = 0.1):
        self.n_components = n_components
        self.epsilon = epsilon
        self.alpha = alpha
        self.t = t
        self.ridge_alpha = ridge_alpha

    def fit(self, X, y):
        self.embedding_ = DiffusionMap(self.n_components, self.epsilon, self.alpha, self.t).fit(X)
        self.ridge_ = Ridge(alpha=self.ridge_alpha).fit(self.embedding_.transform(X), y)
        return self

    def predict(self, X):
        return self.ridge_.predict(self.embedding_.transform(X))

def binary_columns(X: pd.DataFrame):
    """
    Columns whose values are all 0 or 1 (fingerprint bits).
    """
    return X.columns[X.isin([0, 1]).all()]

def continuous_columns(X: pd.DataFrame):
    """
    Every other column (continuous descriptors).
    """
    return X.columns[~X.isin([0, 1]).all()]

# LightGBM refuses a feature name holding " , : [ ] { } outright, and rewrites whitespace in one
LIGHTGBM_REJECTS = re.compile(r'[",:\[\]{}\s]')

def lightgbm_safe_names(X: pd.DataFrame) -> pd.DataFrame:
    """
    The same frame, with every column name spelled the way LightGBM would spell it.
    """
    return X.rename(columns=lambda name: LIGHTGBM_REJECTS.sub('_', name))

def lightgbm_safe_names_out(transformer, names):
    """
    The names lightgbm_safe_names leaves behind, for get_feature_names_out.
    """
    return np.array([LIGHTGBM_REJECTS.sub('_', name) for name in names])

def build_pipeline(estimator):
    """
    Wraps an estimator so preprocessing is fit on training data only.
    Continuous descriptors are standardized and any missing values are KNN-imputed;
    fingerprint bits are passed through unchanged.
    Column types are decided when the pipeline is fit, from the training data.

    Nothing here rescales a heavy-tailed column. A descriptor that spans many orders of magnitude
    sets its own scale, and standardizing it leaves every ordinary molecule in the same place; the
    one such column in this data, `physchem_Ipc`, is dropped upstream instead (`columns.EXCLUDED_FEATURES`),
    so no model sees it. If a new descriptor ever behaves that way, exclude it there too rather than
    compressing it here - see docs/PIPELINE.md.

    The preprocessing hands on a bare array, except to LightGBM (see below), which gets named columns.
    """
    preprocess = ColumnTransformer([
        # Scale before imputing so the imputer's neighbor distances aren't dominated by large-valued
        # descriptors
        ('continuous', make_pipeline(StandardScaler(), KNNImputer()),
         continuous_columns),
        ('binary', 'passthrough', binary_columns),
    ])
    # LightGBM keeps the feature names it invents (Column_0, Column_1, ...) even when it was fitted on
    # an array with none, so scikit-learn warns on every later predict whose input has none - thousands
    # of times over a run that predicts per feature per shuffle per fold. Named columns make the names
    # it reports its real ones, and it stops. No other model here does this. The rename is what makes
    # them nameable at all: LightGBM refuses some characters a feature column can carry.
    if isinstance(estimator, LGBMRegressor):
        preprocess = make_pipeline(preprocess.set_output(transform='pandas'),
                                   FunctionTransformer(lightgbm_safe_names,
                                                       feature_names_out=lightgbm_safe_names_out))
    return make_pipeline(preprocess, estimator)

def with_pca(model, n_components):
    """
    The same pipeline with PCA between the preprocessing and the estimator, so the estimator sees
    n_components directions instead of every descriptor. An int is a component count, a float
    between 0 and 1 the share of variance to keep; None returns the model unchanged.

    It goes after the scaler and imputer, not before: PCA on unscaled descriptors would follow
    whichever ones happen to have the largest units. Being inside the pipeline, it is refit on each
    fold's training rows, so it never sees the rows it is scored against.

    Worth it for a kernel that weights every input alike - the Gaussian process shares one lengthscale
    across ~200 descriptors that carry nearer 13 independent directions. A diffusion map already
    reduces on its own and gains nothing.
    """
    if n_components is None:
        return model
    steps = list(model.steps)
    return Pipeline(steps[:-1] + [('pca', PCA(n_components=n_components, random_state=0))] + steps[-1:])

def bagged_linear_regression(n_estimators: int = 100, **params):
    """
    Bagged ordinary least squares: each of n_estimators linear regressions (realizations)
    is fit on a bootstrap sample of the training data, and predictions are their average.
    Extra params (e.g. max_samples, max_features) go to BaggingRegressor.
    """
    params = {'n_estimators': n_estimators, 'random_state': 0, 'n_jobs': -1, **params}
    return build_pipeline(BaggingRegressor(LinearRegression(), **params))

def ridge_regression(**params):
    """
    L2-regularized least squares. Extra params go to Ridge, and alpha overrides the default below.

    alpha defaults to 1000, not scikit-learn's 1.0: with thousands of fingerprint columns and a few
    hundred rows, alpha=1.0 barely regularizes and scores worse than predicting the mean
    (R2 -0.74 on a scaffold split, against +0.32 at alpha=1000).
    """
    params = {'alpha': 1000.0, **params}
    return build_pipeline(Ridge(**params))

def ols(**params):
    """
    Plain least squares, no regularization. Only honest on a feature set smaller than the number of
    training rows - on the fingerprint blocks the design is singular and the fit is meaningless
    (see bagged_linear). Meant for the continuous blocks.
    """
    return build_pipeline(LinearRegression(**params))

def lasso_regression(**params):
    """
    L1-regularized least squares, which drives most coefficients to exactly zero and so doubles as
    feature selection. Extra params go to Lasso; alpha overrides the default below.

    alpha defaults to 0.01 rather than scikit-learn's 1.0, which on standardized features here
    zeroes every coefficient and predicts the mean.
    """
    params = {'alpha': 0.01, 'max_iter': 10000, 'random_state': 0, **params}
    return build_pipeline(Lasso(**params))

def random_forest(**params):
    """
    Random forest of regression trees. Extra params (e.g. n_estimators, max_features)
    go to RandomForestRegressor.

    max_features defaults to 'sqrt', not scikit-learn's 1.0 for regression: with ~190 descriptors
    that largely restate one another (weight, heavy-atom weight, valence electrons and molar
    refractivity all measure size), every tree offered every column splits on the same few and the
    forest becomes a handful of correlated trees. Sampling sqrt(n) of them per split decorrelates the
    ensemble, which is what makes averaging pay.

    n_estimators defaults to 500, not 100, because the narrower per-split choice needs more trees to
    average out. 500 trees on a few hundred rows still fits in about a second.

    Measured over ten scaffold-CV fold seeds: -0.008 weighted RMSE on the four used to choose it and
    -0.004 on six held out from that choice, winning 9 of the 10. A single fold seed cannot resolve a
    difference this size - the seed-to-seed spread is about 0.01 - so re-measure over seeds rather
    than on one run before changing these.
    """
    params = {'random_state': 0, 'n_jobs': -1, 'n_estimators': 500, 'max_features': 'sqrt', **params}
    return build_pipeline(RandomForestRegressor(**params))

def xgboost(**params):
    """
    Gradient-boosted trees. Extra params (e.g. n_estimators, learning_rate, max_depth)
    go to XGBRegressor.
    """
    params = {'random_state': 0, 'n_jobs': -1, **params}
    return build_pipeline(XGBRegressor(**params))

def lightgbm(**params):
    """
    Leaf-wise gradient-boosted trees. Extra params (e.g. n_estimators, learning_rate, num_leaves)
    go to LGBMRegressor.

    verbose=-1 silences the "no further splits with positive gain" notes this dataset provokes: with
    a few hundred rows many leaves hit min_child_samples, which is expected, not a problem to report
    once per fold per tree.
    """
    params = {'random_state': 0, 'n_jobs': -1, 'verbose': -1, **params}
    return build_pipeline(LGBMRegressor(**params))

def gaussian_process(**params):
    """
    Gaussian process with an RBF + Linear kernel. Extra params (ard, max_iters, restarts) go to
    GPyRegressor.
    """
    return build_pipeline(GPyRegressor(**params))

def diffusion_map(**params):
    """
    Ridge regression on diffusion-map coordinates. Extra params (n_components, epsilon, alpha, t,
    ridge_alpha) go to DiffusionMapRegressor.
    """
    return build_pipeline(DiffusionMapRegressor(**params))

def sparse_regression(**params):
    """
    Best subset selection: least squares keeping at most k coefficients, solved exactly with Gurobi.
    Extra params (k, gamma, work_limit, ...) go to SparseRegressor.
    """
    return build_pipeline(SparseRegressor(**params))

def sparse_regression_cv(**params):
    """
    Best subset selection with k chosen by cross-validation within each fit, on the chemical series
    main.py passes it. Extra params (k_grid, cv, gamma, ...) go to SparseRegressorCV.
    """
    return build_pipeline(SparseRegressorCV(**params))

# Models main.py can run, by name; each builder takes hyperparameters as keyword arguments
MODELS = {
    'bagged_linear': bagged_linear_regression,
    'ols': ols,
    'ridge': ridge_regression,
    'lasso': lasso_regression,
    'random_forest': random_forest,
    'xgboost': xgboost,
    'lightgbm': lightgbm,
    'gaussian_process': gaussian_process,
    'diffusion_map': diffusion_map,
    'sparse_regression': sparse_regression,
    'sparse_regression_cv': sparse_regression_cv,
}
