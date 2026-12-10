"""
Best subset selection: least squares with at most k non-zero coefficients, solved to proven
optimality by Gurobi.

The method is the dual cutting-plane (outer approximation) algorithm of Bertsimas et al., with a
first-order warm start. docs/PIPELINE.md describes where it sits in the pipeline.
"""
import warnings

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupKFold, KFold

# Gurobi status codes to their names, for status_. GRB.Status is a C type, so vars() is empty on it
STATUS_NAMES = {getattr(GRB.Status, name): name for name in dir(GRB.Status) if name.isupper()}

def ridge_on_support(X, y, support, lam):
    """
    Ridge fit restricted to the given columns: its objective, its coefficients and the residual.

    The objective 0.5*||y - X_s b||^2 + (lam/2)*||b||^2 is also the dual value c(s) the cutting
    planes are built from, so this one function serves the oracle, the warm start's polish step,
    the local search and the final coefficients.
    """
    support = np.asarray(support, dtype=int)
    if support.size == 0:
        return 0.5 * float(y @ y), np.zeros(0), y
    Xs = X[:, support]
    gram = Xs.T @ Xs + lam * np.eye(support.size)
    beta = np.linalg.solve(gram, Xs.T @ y)
    residual = y - Xs @ beta
    return 0.5 * float(y @ residual), beta, residual

def hard_threshold(values, k):
    """
    The k largest-magnitude entries of values, the rest set to zero.

    Ties break by lowest index: argsort is stable, where argpartition leaves tie order unspecified
    and so would make a fit irreproducible.
    """
    kept = np.argsort(-np.abs(values), kind='stable')[:k]
    out = np.zeros_like(values)
    out[kept] = values[kept]
    return out

def swap_scores(X, y, kept, lam):
    """
    The objective that adding each column of X to the support `kept` would give, all columns at once.

    A rank-one update of the bordered inverse, so scoring every candidate costs one solve rather
    than one refit each. Columns already in `kept` score meaninglessly; the caller excludes them.
    """
    base, _, residual = ridge_on_support(X, y, kept, lam)
    kept = np.asarray(kept, dtype=int)
    if kept.size == 0:
        variance = (X ** 2).sum(axis=0) + lam
    else:
        Xk = X[:, kept]
        gram = Xk.T @ Xk + lam * np.eye(kept.size)
        cross = Xk.T @ X
        variance = (X ** 2).sum(axis=0) + lam - np.einsum('ij,ij->j', cross, np.linalg.solve(gram, cross))
    return base - (X.T @ residual) ** 2 / (2.0 * variance)

class SparseRegressor(RegressorMixin, BaseEstimator):
    """
    Least squares with a ridge term and at most k non-zero coefficients, solved exactly with Gurobi.

    Minimizes 0.5*||y - X b||^2 + (1/(2*gamma))*||b||^2 subject to ||b||_0 <= k. A first-order
    hard-thresholding pass plus a one-swap local search supplies the warm start; a cutting-plane
    master problem over the support then proves optimality.

    gamma is 0.1, which is Ridge(alpha=1/gamma=10): the two objectives agree exactly at
    alpha = 1/gamma, and ridge_regression's alpha=1000 would shrink a standardized coefficient to
    30% of itself, leaving little of a k-coefficient model.

    k is 5. On the public data out-of-fold RMSE falls from k=2 to k=5 (0.579 to 0.561, against
    ridge's 0.563 on all 196) and rises again by k=10 (0.584), and reading that curve is optimistic
    - it picks k on the same folds that score it. sparse_regression_cv chooses k honestly, on an
    inner split of each fold's training rows, and lands lower still, at 2 or 3.

    The budget is Gurobi's deterministic WorkLimit rather than a wall-clock limit, and threads is 1,
    so two fits of the same data agree bit for bit. work_limit is 2 because at the default feature
    width the search does not close its gap however long it runs - budgets of 1, 5, 15 and 60 work
    units return the same subset, objective and gap - so a larger one buys time, not an answer.
    Raise it on a narrower feature set, where the gap does close. See docs/EVALUATION.md.
    """

    def __init__(self, k: int = 5, gamma: float = 0.1, n_restarts: int = 5, max_iter: int = 100,
                 local_search: bool = True, work_limit: float = 2.0, mip_gap: float = 1e-4,
                 threads: int = 1, max_features: int = 1000, random_state: int = 0,
                 verbose: bool = False):
        self.k = k
        self.gamma = gamma
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.local_search = local_search
        self.work_limit = work_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.max_features = max_features
        self.random_state = random_state
        self.verbose = verbose

    def _descend(self, X, y, start, k, lam, lipschitz):
        """
        Hard-thresholding gradient descent from one start, returning the support it reaches.
        """
        beta = start
        seen = set()
        for _ in range(self.max_iter):
            gradient = X.T @ (X @ beta - y) + lam * beta
            beta = hard_threshold(beta - gradient / lipschitz, k)
            support = tuple(np.flatnonzero(beta))
            if support in seen:
                break
            seen.add(support)
        return np.flatnonzero(beta)

    def _improve(self, X, y, support, lam):
        """
        Best-improvement one-swap local search, until no exchange of a selected column for an
        unselected one lowers the objective.
        """
        best = ridge_on_support(X, y, support, lam)[0]
        for _ in range(X.shape[1]):
            # The whole pass is scored against one support, then the single best swap is applied:
            # exchanging columns while still iterating over them would mix the two supports
            candidate = None
            for dropped in support:
                kept = support[support != dropped]
                scores = swap_scores(X, y, kept, lam)
                scores[kept] = np.inf
                added = int(np.argmin(scores))
                if scores[added] < best - 1e-12:
                    best, candidate = scores[added], np.sort(np.append(kept, added))
            if candidate is None:
                break
            support = candidate
        return support, best

    def _warm_start(self, X, y, k, lam):
        """
        Supports found by the first-order method from several starts, best first, each polished by
        the local search so that each is both a usable incumbent and a usable cut.
        """
        rng = np.random.default_rng(self.random_state)
        n, p = X.shape
        lipschitz = (1 + 1e-6) * (np.linalg.eigvalsh(X.T @ X if p <= n else X @ X.T)[-1] + lam)
        full = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)
        marginal = (X.T @ y) / (X ** 2).sum(axis=0)
        starts = [np.zeros(p), hard_threshold(full, k), hard_threshold(marginal, k)]
        starts += [hard_threshold(rng.normal(scale=full.std() or 1.0, size=p), k)
                   for _ in range(self.n_restarts)]
        found = {}
        for start in starts:
            support = self._descend(X, y, start, k, lam, lipschitz)
            if self.local_search:
                support, objective = self._improve(X, y, support, lam)
            else:
                objective = ridge_on_support(X, y, support, lam)[0]
            found[tuple(support)] = objective
        ordered = sorted(found.items(), key=lambda item: item[1])
        return [np.asarray(support, dtype=int) for support, _ in ordered]

    def _solve(self, X, y, k, lam, seeds):
        """
        The cutting-plane master problem: minimize eta over supports of size at most k, with
        eta >= c(s_bar) + <grad c(s_bar), s - s_bar> added lazily at every integer solution.
        """
        p = X.shape[1]
        gamma = 1.0 / lam
        # c(s) cannot rise as features are added, so the full-support value bounds eta from below
        full_objective = ridge_on_support(X, y, np.arange(p), lam)[0]
        params = {'OutputFlag': int(self.verbose), 'Seed': self.random_state, 'Threads': self.threads,
                  'WorkLimit': self.work_limit, 'MIPGap': self.mip_gap, 'LazyConstraints': 1}
        if not self.verbose:
            params['LogFile'] = ''
        with gp.Env(params=params) as env, gp.Model(env=env) as model:
            z = model.addMVar(p, vtype=GRB.BINARY, name='z')
            eta = model.addVar(lb=full_objective, name='eta')
            model.addConstr(z.sum() <= k, name='budget')
            model.setObjective(eta, GRB.MINIMIZE)
            for support in seeds:
                constant, gradient = _cut(X, y, support, lam, gamma, p)
                model.addConstr(eta >= constant + gradient @ z)
            start = np.zeros(p)
            start[seeds[0]] = 1.0
            z.Start = start
            model._state = {'X': X, 'y': y, 'lam': lam, 'gamma': gamma, 'cuts': 0,
                            'objective': ridge_on_support(X, y, seeds[0], lam)[0],
                            'support': seeds[0]}
            model._z, model._eta = z, eta
            model.optimize(_add_cut)
            state = model._state
            gap = float(model.MIPGap) if model.SolCount else float('inf')
            return (state['support'], state['objective'], state['cuts'], gap,
                    STATUS_NAMES.get(model.Status, str(model.Status)), float(model.Work))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self.k < 1:
            raise ValueError(f'k must be at least 1, got {self.k}.')
        if self.gamma <= 0:
            raise ValueError(f'gamma must be positive, got {self.gamma}: the cutting planes come from '
                             'a finite ridge term and have no unregularized limit.')
        self.n_features_in_ = X.shape[1]
        # Center rather than fit an intercept variable: minimizing over an unpenalized intercept
        # leaves exactly the centered problem, which also keeps the intercept out of the k budget.
        # What arrives here is not already centered - the imputer runs after the scaler, and the
        # binary columns are passed through untouched
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        # A column constant within one fold carries nothing and would waste a slot in the budget
        spread = (Xc ** 2).sum(axis=0)
        usable = np.flatnonzero(spread > 1e-12 * max(1.0, float(spread.max(initial=0.0))))
        self.dropped_ = np.setdiff1d(np.arange(self.n_features_in_), usable)
        if usable.size > self.max_features:
            raise ValueError(
                f'{usable.size} features is more than max_features={self.max_features}. A mixed-integer '
                'solve that wide would dominate a cross-validation run: choose fewer feature blocks '
                '(--blocks), or raise max_features knowing the cost.')
        lam = 1.0 / self.gamma
        Xu = Xc[:, usable]
        self.k_ = min(self.k, usable.size)
        if self.k_ >= usable.size:
            # The budget cannot bind, so ridge on every usable column already is the optimum
            selected = np.arange(usable.size)
            objective, beta, _ = ridge_on_support(Xu, yc, selected, lam)
            self.warm_start_objective_, self.n_cuts_, self.mip_gap_ = objective, 0, 0.0
            self.status_, self.work_ = 'OPTIMAL', 0.0
        else:
            seeds = self._warm_start(Xu, yc, self.k_, lam)
            self.warm_start_objective_ = ridge_on_support(Xu, yc, seeds[0], lam)[0]
            (selected, objective, self.n_cuts_, self.mip_gap_,
             self.status_, self.work_) = self._solve(Xu, yc, self.k_, lam, seeds)
            beta = ridge_on_support(Xu, yc, selected, lam)[1]
            if self.status_ != 'OPTIMAL':
                warnings.warn(
                    f'The solve stopped at {self.status_} with a {self.mip_gap_:.3%} gap, so this is the '
                    'best subset found rather than a proven best subset; raise work_limit.')
        self.objective_ = objective
        self.coef_ = np.zeros(self.n_features_in_)
        self.coef_[usable[selected]] = beta
        self.selected_ = np.sort(usable[selected])
        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[self.selected_] = True
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

class SparseRegressorCV(RegressorMixin, BaseEstimator):
    """
    SparseRegressor with k chosen by cross-validation inside each fit, then refit on every row.

    fit takes groups, the chemical series of each row, and holds whole series out of its inner folds
    the way the outer split does; without them it warns and splits at random, which lets analogues of
    a held-out molecule help choose k. main.py passes them through cross_validate_model.

    k_grid stops at 20 and reaches down to 2 because that is the range the public data uses: its
    out-of-fold RMSE is already worse at k=20 than at k=2, and each outer fold here picks 2, 3 or 5.

    Written out rather than wrapped in GridSearchCV because routing groups through that would mean
    turning on scikit-learn's global metadata routing, which changes how every other model is fit.
    """

    # scikit-learn reads the hyperparameters off this signature, so they are spelled out rather than
    # collected with **params, which clone() rejects
    def __init__(self, k_grid=(2, 3, 5, 10, 20), cv: int = 3, gamma: float = 0.1, n_restarts: int = 5,
                 max_iter: int = 100, local_search: bool = True, work_limit: float = 2.0,
                 mip_gap: float = 1e-4, threads: int = 1, max_features: int = 1000,
                 random_state: int = 0, verbose: bool = False):
        self.k_grid = k_grid
        self.cv = cv
        self.gamma = gamma
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.local_search = local_search
        self.work_limit = work_limit
        self.mip_gap = mip_gap
        self.threads = threads
        self.max_features = max_features
        self.random_state = random_state
        self.verbose = verbose

    def _solver(self, k):
        """One SparseRegressor at this k, carrying every solver setting this estimator was given."""
        return SparseRegressor(
            k=k, gamma=self.gamma, n_restarts=self.n_restarts, max_iter=self.max_iter,
            local_search=self.local_search, work_limit=self.work_limit, mip_gap=self.mip_gap,
            threads=self.threads, max_features=self.max_features, random_state=self.random_state,
            verbose=self.verbose)

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if groups is None:
            warnings.warn('No groups given, so k is chosen on a random split while the run holds out whole '
                          'chemical series; the k it picks is the more optimistic for it.')
            splitter = KFold(self.cv, shuffle=True, random_state=self.random_state).split(X)
        else:
            splitter = GroupKFold(self.cv, shuffle=True,
                                  random_state=self.random_state).split(X, y, np.asarray(groups))
        folds = list(splitter)
        # A k above the features available is the same model as k = n_features, so score it once
        grid = sorted({min(k, X.shape[1]) for k in self.k_grid})
        self.cv_results_ = {}
        for k in grid:
            errors = [np.sqrt(np.mean((y[test] - self._solver(k).fit(X[train], y[train])
                                       .predict(X[test])) ** 2)) for train, test in folds]
            self.cv_results_[k] = float(np.mean(errors))
        self.best_k_ = min(self.cv_results_, key=self.cv_results_.get)
        self.estimator_ = self._solver(self.best_k_).fit(X, y)
        self.coef_, self.intercept_ = self.estimator_.coef_, self.estimator_.intercept_
        self.support_, self.selected_ = self.estimator_.support_, self.estimator_.selected_
        self.n_features_in_ = self.estimator_.n_features_in_
        # Carried up so a run of this model reports what its solver did, as the fixed-k one does
        for attribute in ('objective_', 'mip_gap_', 'status_', 'n_cuts_', 'work_'):
            setattr(self, attribute, getattr(self.estimator_, attribute))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

def _cut(X, y, support, lam, gamma, p):
    """
    The supporting hyperplane of c at this support, as (constant, gradient): c(s) is bounded below
    by constant + gradient @ s everywhere.
    """
    objective, _, residual = ridge_on_support(X, y, support, lam)
    gradient = -0.5 * gamma * (X.T @ residual) ** 2
    indicator = np.zeros(p)
    indicator[np.asarray(support, dtype=int)] = 1.0
    return float(objective - gradient @ indicator), gradient

def _add_cut(model, where):
    """
    Lazy-constraint callback: cuts off any integer support whose eta understates its true cost.
    """
    if where != GRB.Callback.MIPSOL:
        return
    state = model._state
    indicator = np.round(model.cbGetSolution(model._z))
    support = np.flatnonzero(indicator)
    objective, _, residual = ridge_on_support(state['X'], state['y'], support, state['lam'])
    if objective < state['objective']:
        state['objective'], state['support'] = objective, support
    if model.cbGetSolution(model._eta) < objective - 1e-9:
        gradient = -0.5 * state['gamma'] * (state['X'].T @ residual) ** 2
        model.cbLazy(model._eta >= float(objective - gradient @ indicator) + gradient @ model._z)
        state['cuts'] += 1
