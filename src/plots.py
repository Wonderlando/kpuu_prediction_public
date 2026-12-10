import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BLUE = '#2a78d6'
RED = '#d6342a'
PURPLE = '#7a4fbf'
# For points a plot has to mark rather than draw in place, such as leverage past the x axis limit
ORANGE = '#d6632a'
INK = '#0b0b0b'
INK_MUTED = '#52514e'
GRID = '#e5e5e5'

# One colour per dataset, used by every chart that compares them so a reader learns the mapping once
DATASET_COLORS = {'public': BLUE, 'internal': RED, 'combined': PURPLE}

# Okabe-Ito, the standard colour-vision-safe qualitative palette. It is here for the dimensions that
# are NOT the dataset - the cross-validation split, above all - so that a second dimension in the same
# notebook never borrows a dataset's hue and makes blue mean two things. DATASET_COLORS above stays
# the one palette for public / internal / combined.
#
# Blue is deliberately left out of the names a caller reaches for first: OKABE_ITO['blue'] is close
# enough to BLUE above to be confused with 'public' at a glance.
OKABE_ITO = {'orange': '#E69F00', 'sky_blue': '#56B4E9', 'bluish_green': '#009E73',
             'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00',
             'reddish_purple': '#CC79A7', 'black': '#000000'}

# Tried in order; the first one installed wins, so this degrades gracefully off Windows
FONT_STACK = ['Segoe UI', 'Helvetica Neue', 'Arial', 'DejaVu Sans']

def use_project_style():
    """
    Apply the project's look to every plot made afterwards: the font stack above, lighter spines and
    grid, and no heavy black. Opt-in rather than applied at import, so importing this module never
    changes a notebook's plots behind the reader's back.
    """
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': FONT_STACK,
        'axes.titlesize': 12, 'axes.titleweight': 'semibold', 'axes.labelsize': 10,
        'axes.labelcolor': INK_MUTED, 'axes.edgecolor': '#c9c9c9',
        'xtick.color': INK_MUTED, 'ytick.color': INK_MUTED,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'figure.titlesize': 14, 'figure.titleweight': 'semibold',
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })

def underlined(text):
    """
    text underlined, for a figure title.

    Matplotlib has no underline: its mathtext does not implement \\underline, and drawing a rule under
    a title means measuring the text after a render pass. Appending U+0332 COMBINING LOW LINE to each
    character gets there with no layout work, and every font in FONT_STACK carries the glyph.
    """
    return ''.join(c + '̲' for c in text)

def style_axes(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_MUTED)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

def add_fold_bands(ax, lo, hi):
    """
    Identity line plus 2-fold (shaded) and 3-fold (dashed) bands, in log10 units.
    """
    x = np.array([lo, hi])
    ax.fill_between(x, x - np.log10(2), x + np.log10(2), color=GRID, alpha=0.7, linewidth=0, label='Within 2-fold')
    for sign in (-1, 1):
        ax.plot(x, x + sign * np.log10(3), color=INK_MUTED, linewidth=0.8, linestyle='--',
                label='3-fold' if sign == 1 else None)
    ax.plot(x, x, color=INK_MUTED, linewidth=1, label='Perfect prediction')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')

def axis_limits(*values, pad=0.15):
    lo = min(np.nanmin(v) for v in values)
    hi = max(np.nanmax(v) for v in values)
    span = hi - lo
    return lo - pad * span, hi + pad * span

def plot_true_vs_predicted(preds: pd.DataFrame, metrics: pd.Series | None = None, ax=None, title=None,
                           color=BLUE):
    """
    Measured vs held-out predicted log10 Kp,uu, one point per molecule.
    preds has y_true and y_pred columns (from evaluate.prediction_table);
    metrics (from evaluate.regression_metrics) is printed in the corner if given.
    color is the dot colour, so a dataset can keep one colour across a report.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6.5))
    lo, hi = axis_limits(preds['y_true'], preds['y_pred'])
    add_fold_bands(ax, lo, hi)
    ax.scatter(preds['y_true'], preds['y_pred'], s=36, color=color, alpha=0.85,
               edgecolors='white', linewidths=0.6, label=f'Molecules (n={len(preds)})', zorder=3)
    if metrics is not None:
        ax.text(0.03, 0.97,
                f"R² = {metrics['r2']:.2f}\nRMSE = {metrics['rmse']:.2f}\n"
                f"Within 2-fold = {metrics['within_2fold']:.0%}\nWithin 3-fold = {metrics['within_3fold']:.0%}",
                transform=ax.transAxes, va='top', color=INK, fontsize=9,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=GRID))
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    style_axes(ax, 'Measured log10 Kp,uu', 'Predicted log10 Kp,uu (held out)', title)
    return ax

def plot_williams(table: pd.DataFrame, residual_limit: float, ax=None, title=None, max_leverage=None,
                  color=BLUE):
    """
    Out-of-fold Williams plot: standardized residual vs leverage relative to each row's fold cut-off h*.
    table has relative_leverage and std_residual columns (from evaluate.held_out_williams). Rows right of
    the dashed line at 1 are outside their fold model's applicability domain; rows beyond ±residual_limit
    are response outliers.

    max_leverage bounds the x axis. A single row can sit hundreds of times past h* - digoxin, the
    heaviest molecule in the public data, lands at 233x - which squashes every other
    point against the left edge and hides the structure the plot exists to show. Such rows are drawn at
    the limit as hollow triangles and counted in the legend, never silently dropped: a point outside the
    domain is the plot's whole subject. None keeps the full range.

    color is the dot colour, so a Williams plot can match the dataset's colour elsewhere in a report.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    leverage, residual = table['relative_leverage'], table['std_residual']
    beyond = leverage > max_leverage if max_leverage is not None else pd.Series(False, index=table.index)
    inside = (~beyond) & (leverage <= 1) & (residual.abs() <= residual_limit)

    # Shade the region that is inside the domain on both axes, so "fine" reads at a glance.
    # fill_between, not axhspan: axhspan's xmax is an axes fraction, so it would shade the whole
    # width and say the opposite of what is meant. Leverage is non-negative, so 0 is the left edge.
    ax.fill_between([0, 1], -residual_limit, residual_limit, color=GRID, alpha=0.5,
                    linewidth=0, zorder=0)
    ax.scatter(leverage[inside], residual[inside], s=26, color=color, alpha=0.55,
               edgecolors='white', linewidths=0.5, label=f'Within the domain (n={int(inside.sum())})', zorder=3)
    flagged = (~beyond) & (~inside)
    if flagged.any():
        ax.scatter(leverage[flagged], residual[flagged], s=46, color=color, alpha=0.95,
                   edgecolors=INK, linewidths=0.7, zorder=4,
                   label=f'Flagged (n={int(flagged.sum())})')
    if beyond.any():
        ax.scatter([max_leverage] * int(beyond.sum()), residual[beyond], s=120, marker='>',
                   facecolors='none', edgecolors=ORANGE, linewidths=1.8, zorder=5,
                   label=f'{int(beyond.sum())} off scale (max {leverage.max():.0f}×h*)')
        ax.set_xlim(right=max_leverage * 1.06)
    ax.axvline(1, color=INK, linewidth=1.1, linestyle=(0, (5, 3)), zorder=2)
    ax.annotate('h*', xy=(1, ax.get_ylim()[1]), xytext=(3, -2), textcoords='offset points',
                fontsize=9, color=INK, va='top', fontweight='semibold')
    for sign in (-1, 1):
        ax.axhline(sign * residual_limit, color=INK_MUTED, linewidth=0.8, linestyle=(0, (2, 3)), zorder=2)
    ax.axhline(0, color=GRID, linewidth=1, zorder=1)
    # Upper right: the dots bunch at low leverage on the left, and anything drawn at the x limit is
    # an off-scale marker at mid height, so a legend in the lower right sits on top of it
    ax.legend(loc='upper right', frameon=True, framealpha=0.92, edgecolor=GRID, fontsize=8.5)
    style_axes(ax, f'Leverage / h*   (right of {1} is outside the domain)',
               f'Standardized residual   (beyond ±{residual_limit} is an outlier)', title)
    return ax

def plot_error_vs_variance(preds: pd.DataFrame, ax=None, title=None, fold_scale: bool = False):
    """
    Out-of-fold error against the spread of the ensemble's members, one dot per row.

    preds needs y_true, y_pred and ensemble_sd (from evaluate.cross_validate_model on a model whose
    members predict independently). The question the plot answers is whether the model knows when it
    is wrong: if disagreement among members tracks error, the spread is a usable confidence measure
    and the right-hand points can be held back for review.
    """
    if 'ensemble_sd' not in preds:
        raise ValueError('preds has no ensemble_sd column; this model has no independently predicting '
                         'members, so there is no spread to plot')
    return _plot_error_vs(preds, 'ensemble_sd', 'Ensemble standard deviation (log10 units)',
                          ax, title, fold_scale)

def plot_error_vs_mahalanobis(preds: pd.DataFrame, ax=None, title=None, fold_scale: bool = False):
    """
    Out-of-fold error against how far the row sits from the training data, one dot per row.

    preds needs y_true, y_pred and relative_mahalanobis (from evaluate.cross_validate_model): the
    row's Mahalanobis distance from its fold's training centroid over that fold's cut-off, so folds
    with different cut-offs share one scale and anything above 1 is outside the applicability domain.

    This is the counterpart of plot_error_vs_variance for the models that have no ensemble to
    disagree, and of the Williams plot for the ones that are not linear. It asks the same question -
    if distance tracks error, the domain is worth acting on - and is drawn the same way, so the two
    can be read side by side in one report.
    """
    if 'relative_mahalanobis' not in preds:
        raise ValueError('preds has no relative_mahalanobis column; no applicability domain was '
                         'measured for this run')
    return _plot_error_vs(preds, 'relative_mahalanobis',
                          'Mahalanobis distance / cut-off   (above 1 is outside the domain)',
                          ax, title, fold_scale)

def plot_error_vs_tanimoto(preds: pd.DataFrame, ax=None, title=None, fold_scale: bool = False):
    """
    Out-of-fold error against how unlike the training molecules the row is, one dot per row.

    preds needs y_true, y_pred and relative_tanimoto: the row's distance to its nearest training
    molecule (1 - the highest Tanimoto similarity, from evaluate.held_out_tanimoto) over its fold's
    cut-off, so folds with different cut-offs share one scale and above 1 is outside the domain.

    Drawn exactly like plot_error_vs_variance and plot_error_vs_mahalanobis. This one measures
    structure rather than the engineered descriptors, so comparing it with the other two says whether
    a model's errors follow the chemistry or the feature engineering.
    """
    if 'relative_tanimoto' not in preds:
        raise ValueError('preds has no relative_tanimoto column; no Tanimoto domain was measured '
                         '(the data may carry no fingerprint columns)')
    return _plot_error_vs(preds, 'relative_tanimoto',
                          'Tanimoto distance to nearest training molecule / cut-off',
                          ax, title, fold_scale)

def _plot_error_vs(preds: pd.DataFrame, column: str, xlabel: str, ax, title, fold_scale: bool):
    """
    The scatter the plots above are made of: out-of-fold error against the column named. One series,
    one colour, so a reader comparing a run's two uncertainty measures is comparing the data and not
    two different chart styles.

    fold_scale=False plots the log fold error |log10 predicted - log10 measured|, the units the model
    is fit in. fold_scale=True plots the fold error itself (2 means a factor of two out either way) on
    a log axis, which is how a pharmacologist reads it. Spearman's rho is annotated because the
    relationship is monotone at best, not linear. Its p-value deliberately is not: with hundreds of
    rows a rho far too small to act on is still highly significant, and printing the two together
    invites reading significance as usefulness. evaluate's *_details still record it.

    Everything is taken as an array, never a Series: preds is indexed by drug name, which repeats, so
    a boolean Series would align on labels and multiply the rows.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5))
    log_error = (preds['y_pred'] - preds['y_true']).abs().to_numpy()
    error = 10 ** log_error if fold_scale else log_error
    x = preds[column].to_numpy(dtype=float)

    ax.scatter(x, error, s=26, color=BLUE, alpha=0.65, edgecolors='white', linewidths=0.5, zorder=3)
    if fold_scale:
        ax.set_yscale('log')
        for fold, style in ((2, '--'), (3, ':')):
            ax.axhline(fold, color=INK_MUTED, linewidth=0.8, linestyle=style, label=f'{fold}-fold')
        ax.legend(loc='best', frameon=False, fontsize=9)

    rho, _ = spearman_with_p(x, error)
    if rho is not None:
        ax.annotate(f'Spearman $\\rho$ = {rho:.2f}   (n = {int(np.isfinite(x).sum())})',
                    xy=(0.03, 0.96), xycoords='axes fraction', va='top', fontsize=10, color=INK,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=GRID, alpha=0.9))
    style_axes(ax, xlabel, 'Fold error' if fold_scale else 'Absolute error (log10 units)', title)
    return ax

PERMUTATION_LABEL = 'Rise in out-of-fold RMSE when shuffled (log10 Kp,uu)'
SHAP_LABEL = 'Mean |SHAP| over held-out rows (log10 Kp,uu)'
GROUPED_LABEL = 'Rise in out-of-fold RMSE when the whole group is shuffled (log10 Kp,uu)'

def plot_feature_importance(importance: pd.DataFrame, top_n: int = 20, ax=None, title=None, color=BLUE,
                            xlabel: str = PERMUTATION_LABEL, unit: str = 'features'):
    """
    Horizontal bar chart of the features that matter most, the strongest at the top.

    importance is evaluate.summarize_importance's table: one row per feature, sorted, with an importance
    column and fold_std, drawn as an error bar. A bar whose error bar reaches past 0 is not separated
    from no effect by this run's folds.

    xlabel names what was measured, since the same chart draws three different things: how much
    shuffling a feature costs the model (evaluate.cross_validate_model, PERMUTATION_LABEL), how far it
    moves predictions (SHAP_LABEL), or what a whole group of correlated features is worth together
    (evaluate.grouped_fold_importance, GROUPED_LABEL). They answer different questions - SHAP never looks at
    the target, and a group's score is not any one feature's - so the axis has to say which is on screen.

    Only the top_n rows are drawn (None draws them all); a run has hundreds, and a bar too short to
    see tells a reader nothing. The count of those left out goes in the x axis label, so the chart never
    looks like the whole feature set - as a second line of the label rather than a free annotation, which
    lands on the tick labels when the bars are short. unit is what that line calls a bar, since the rows
    are features on two of these charts and groups of them on the third.
    """
    shown = importance if top_n is None else importance.head(top_n)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.32 * len(shown) + 1.6))
    # Bars run top-down in rank order: matplotlib's y axis counts upward, so the first row goes last
    y = np.arange(len(shown))[::-1]
    ax.barh(y, shown['importance'], height=0.72, color=color, alpha=0.9,
            xerr=shown['fold_std'], error_kw=dict(ecolor=INK_MUTED, elinewidth=0.9, capsize=2.5))
    ax.set_yticks(y, shown.index)
    ax.axvline(0, color=INK, linewidth=1)
    ax.grid(axis='y', visible=False)
    left_out = len(importance) - len(shown)
    if left_out:
        xlabel += f'\n{len(shown)} of {len(importance)} {unit}; {left_out} less important not shown'
    style_axes(ax, xlabel, '', title)
    return ax

def spearman_with_p(x, y):
    """
    Spearman's rho and its two-sided p-value, or (None, None) when there is nothing to correlate
    (fewer than three usable pairs, or one of them constant).
    """
    usable = pd.Series(x).notna() & pd.Series(y).notna()
    x, y = np.asarray(x)[usable], np.asarray(y)[usable]
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None, None
    result = stats.spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)
