"""
Feature engineering: the step src/prep_data.prepare_data runs after clean_data and before the data
is split into X / y and cross-validation folds. build_features runs the whole step.

Everything here runs on all rows before the folds are made, so it must be row-wise: a row's new
values may depend only on that row. Anything fitted to the data - scaling, imputation, feature
selection, PCA - belongs in the model pipeline (src/models.build_pipeline) instead, which is refit
on the training rows of every fold.

Column names and the feature blocks come from src/columns.py.
"""
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.columns import (CONDITION_PREFIX, DEFAULT_BLOCKS, EXCLUDED_FEATURES, FEATURE_BLOCKS, NON_FEATURES,
                         PKA_ACIDIC, PKA_BASIC, SCAFFOLD_COL, SMILES_COL, block_of,
                         canonical_feature_name)

# The prefix add_derived gives its columns, which is what puts them in the 'derived' feature block
DERIVED_PREFIX = 'derived_'
# The acidic intracellular compartment a weak base accumulates in (lysosome), for the trapping term
PH_LYSOSOME = 5.0
# The descriptors add_derived is built from, without their block prefix. A dataset missing any of
# them simply gets no derived features, which is why they are looked up rather than assumed.
DERIVED_INPUTS = ('MolLogP', 'TPSA', 'MolWt', 'NumHDonors')

# Named feature sets: a selection made at the feature step, like blocks, rather than inside a model.
# 'minimal' is the three descriptors a search over feature-set size arrived at - polarity, size and
# hydrogen bonding - which hold accuracy within 0.025 RMSE of the full feature set. See
# docs/PREPDATA.md; the notebook behind it was removed for confidentiality.
FEATURE_SETS = {
    'minimal': ('physchem_TPSA', 'physchem_MolWt', 'physchem_NumHDonors'),
}

# The pH at which add_ionization turns pKa into the fraction ionized: blood pH
PH = 7.4
# The indicator columns add_conditions makes from assay_method, which add_expansions interacts with
ASSAY_PREFIX = f'{CONDITION_PREFIX}assay_method_'
# Extra terms add_expansions can build, on the continuous features only
EXPANSIONS = ('squared', 'assay_interactions')

def build_features(data: pd.DataFrame, blocks=DEFAULT_BLOCKS, terms=(), features=None):
    """
    The whole feature step: the derived quantities, pKa as the fraction ionized, the measurement
    conditions as features, the chosen feature blocks, any extra terms (see add_expansions), and each
    molecule's scaffold.

    add_derived runs first because it reads the raw pKa, which add_ionization then replaces.

    features names one of FEATURE_SETS, or an explicit list of columns, to cut the blocks down to a
    handful. It happens here rather than inside a model so that the choice is recorded in the run
    details, applies to whichever model is asked for, and leaves models unaware of column names.
    """
    kept = select_blocks(add_conditions(add_ionization(add_derived(data))), blocks)
    kept = select_named(kept, features)
    return add_scaffolds(add_expansions(kept, terms))

def continuous_features(data: pd.DataFrame):
    """
    The feature columns that are not identifiers and not 0/1 indicators, in column order.

    Squaring a 0/1 bit returns the bit, and interacting two indicators just makes a rarer indicator,
    so the expansions below only ever apply to these.
    """
    numeric = data.drop(columns=[c for c in NON_FEATURES if c in data.columns]).select_dtypes('number')
    return [c for c in numeric.columns if not numeric[c].dropna().isin((0, 1)).all()]

def add_expansions(data: pd.DataFrame, terms=()):
    """
    Adds the named extra terms (EXPANSIONS) to the continuous features; terms=() returns data unchanged.

    squared adds x**2 as <column>_sq. assay_interactions adds x times each assay-method indicator as
    <column>_x_<method>, which lets a linear model give a descriptor a different slope per assay -
    the assay-method analysis found exactly that for MolLogP, where homogenate reads low for
    water-loving drugs and high for greasy ones.

    The indicators sum to 1 on every row, so interacting with all of them would reproduce the column
    itself and make the design singular. The first method alphabetically is left out as the reference
    level, and its slope is the plain column's.

    Runs after select_blocks, so it expands the blocks actually being modelled, and before
    add_scaffolds, which only labels rows.
    """
    unknown = [t for t in terms if t not in EXPANSIONS]
    if unknown:
        raise ValueError(f'Unknown term(s) {unknown}; choose from {list(EXPANSIONS)}')
    if not terms:
        return data
    columns = continuous_features(data)
    if not columns:
        warnings.warn(f'No continuous features to expand, so terms {list(terms)} added nothing')
        return data

    new = {}
    if 'squared' in terms:
        new.update({f'{c}_sq': data[c] ** 2 for c in columns})
    if 'assay_interactions' in terms:
        indicators = sorted(c for c in data.columns if c.lower().startswith(ASSAY_PREFIX))
        if len(indicators) < 2:
            warnings.warn(f'{len(indicators)} assay-method indicator(s) in this data, so assay_interactions '
                          'added nothing; one method cannot interact with anything')
        for indicator in indicators[1:]:
            method = indicator[len(ASSAY_PREFIX):]
            new.update({f'{c}_x_{method}': data[c] * data[indicator] for c in columns})
    return pd.concat([data, pd.DataFrame(new, index=data.index)], axis=1)

def _desirability(x, good, bad):
    """
    Wager's piecewise-linear desirability: 1 where x is at or beyond good, falling to 0 at bad.
    good > bad reads the other way round, which is what lets one helper serve both directions.
    """
    return np.clip((bad - x) / (bad - good), 0.0, 1.0)

def logd(data: pd.DataFrame, ph: float = PH):
    """
    log D at ph: the lipophilicity of the species actually present, which is what crosses a membrane.
    log P describes the neutral molecule, and most CNS drugs are substantially ionized at blood pH.

    The no-such-site sentinels need no special case: 10**-inf is 0, so a molecule without a basic
    site contributes nothing to the basic term and likewise for the acidic one.
    """
    with np.errstate(over='ignore'):
        ionized = 10.0 ** (data[PKA_BASIC].astype(float) - ph) + 10.0 ** (ph - data[PKA_ACIDIC].astype(float))
    return data[f'physchem_MolLogP'].astype(float) - np.log10(1.0 + ionized)

def add_derived(data: pd.DataFrame):
    """
    Quantities a medicinal chemist would reason about, computed row-wise from the supplied
    descriptors and the raw pKa: the 'derived' feature block.

    | column | is |
    |---|---|
    | derived_logd | log D at blood pH - the lipophilicity of the species actually present |
    | derived_cns_mpo | Wager's CNS MPO desirability score (0-6), the standard CNS-likeness composite |
    | derived_lysosomal_trapping | log10 of how far a weak base concentrates in an acidic compartment |
    | derived_tpsa_per_mw | polar surface area per dalton - polarity independent of size |

    None of these is new information: each is a function of columns already present, so a model free
    to fit arbitrary shapes can in principle recover them. Measured over ten scaffold-CV fold seeds
    they are worth about -0.001 weighted RMSE - real in direction (eight wins, two ties, no losses)
    but far below the ~0.01 spread between seeds. They are here to be read, not for the score:
    derived_cns_mpo and derived_logd are the quantities a project team actually triages on.

    The trapping term is the pH-partition hypothesis: a base that is neutral in plasma turns ionized,
    and so is held, in an acidic compartment. It should raise whole-brain (homogenate) Kp,uu without
    raising the extracellular (microdialysis) one, so it is expected to matter per assay method - see
    add_expansions' assay_interactions.

    A dataset lacking any of DERIVED_INPUTS or the pKa gets no derived columns rather than an error,
    so the block is simply empty there.
    """
    needed = [f'physchem_{name}' for name in DERIVED_INPUTS] + [PKA_ACIDIC, PKA_BASIC]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        warnings.warn(f'No derived features: {len(missing)} of the columns they are built from are '
                      f'missing ({missing[:4]}). The derived block will be empty.')
        return data
    column = lambda name: data[f'physchem_{name}'].astype(float)
    pka_basic = data[PKA_BASIC].astype(float)
    at_blood_ph = logd(data)
    with np.errstate(over='ignore'):
        # How far a weak base concentrates in an acidic compartment, at equilibrium
        trapping = np.log10((1 + 10.0 ** (pka_basic - PH_LYSOSOME)) / (1 + 10.0 ** (pka_basic - PH)))
    mpo = (_desirability(column('MolLogP'), 3.0, 5.0)
           + _desirability(at_blood_ph, 2.0, 4.0)
           + _desirability(column('MolWt'), 360.0, 500.0)
           + _desirability(column('NumHDonors'), 0.5, 3.5)
           # TPSA is wanted in a window, not at one end: too little and it is not polar enough to be
           # soluble, too much and it does not cross. Below 40 it rises, above 90 it falls.
           + np.minimum(_desirability(-column('TPSA'), -40.0, -20.0),
                        _desirability(column('TPSA'), 90.0, 120.0))
           # A molecule with no basic site is as desirable here as a very weak base, not NaN
           + _desirability(pka_basic.replace(-np.inf, -30.0), 8.0, 10.0))
    new = pd.DataFrame({
        f'{DERIVED_PREFIX}logd': at_blood_ph,
        f'{DERIVED_PREFIX}cns_mpo': mpo,
        f'{DERIVED_PREFIX}lysosomal_trapping': trapping,
        f'{DERIVED_PREFIX}tpsa_per_mw': column('TPSA') / column('MolWt'),
    }, index=data.index)
    # An infinity here would survive scaling and wreck the fit; NaN is imputed in the model pipeline
    return pd.concat([data, new.replace([np.inf, -np.inf], np.nan)], axis=1)

def add_ionization(data: pd.DataFrame):
    """
    Replaces the pKa columns with the fraction of each site ionized at blood pH (Henderson-Hasselbalch):
    the acidic site deprotonated, the basic one protonated. A pKa of +inf (acid) or -inf (base) means no
    such site and gives 0; NaN means unknown and stays NaN, for the model pipeline to impute.
    """
    sign = {PKA_ACIDIC: 1, PKA_BASIC: -1}
    pka = [c for c in sign if c in data.columns]
    ionized = pd.DataFrame({f'{c}_ionized_pH{PH}': 1 / (1 + 10 ** (sign[c] * (data[c] - PH))) for c in pka},
                           index=data.index)
    return pd.concat([data.drop(columns=pka), ionized], axis=1)

def add_conditions(data: pd.DataFrame):
    """
    Turns the measurement conditions into features of the conditions block: every column that is
    neither a NON_FEATURES column nor in a feature block, such as the public data's assay_method or
    the internal file's experimental conditions, found by that rule and never by name. A text column
    becomes one 0/1 column per value (condition_<column>_<value>); a numeric one is kept as it is
    (condition_<column>), so a numeric code is read as a number.

    Every run warns which columns these were, so that a new non-feature column in a future file - one
    derived from the target, say - cannot become a feature unnoticed. The values to encode are taken
    from all rows, which reveals no target: at worst a fold's training rows lack a value its test rows
    have, and its column is all 0 there.
    """
    conditions = [c for c in data.columns if c not in NON_FEATURES and block_of(c) is None]
    if not conditions:
        return data
    warnings.warn(f'Using {len(conditions)} column(s) outside the feature blocks as measurement conditions '
                  f'(the conditions block): {conditions}. Check that none of them is derived from the target.')
    text = [c for c in conditions if not pd.api.types.is_numeric_dtype(data[c])]
    encoded = pd.get_dummies(data[conditions], columns=text, dtype=int).add_prefix(CONDITION_PREFIX) #one-hot encoding
    return pd.concat([data.drop(columns=conditions), encoded], axis=1)

def excluded(column: str) -> bool:
    """Whether a feature column is in EXCLUDED_FEATURES, under either dataset's spelling of it."""
    return canonical_feature_name(column).lower() in EXCLUDED_FEATURES

def select_named(data: pd.DataFrame, features=None):
    """
    Cuts the feature columns down to the named ones, keeping every NON_FEATURES column.

    features is None (keep everything), a key of FEATURE_SETS, or an explicit list of column names.
    Names are matched canonically, so a set written as physchem_TPSA also finds the internal file's
    RDKit_TPSA. A name no dataset provides raises, because silently modelling on fewer features than
    asked for is worse than failing.
    """
    if features is None:
        return data
    names = FEATURE_SETS[features] if isinstance(features, str) else tuple(features)
    wanted = {canonical_feature_name(c) for c in names}
    identity = [c for c in data.columns if c in NON_FEATURES]
    kept = [c for c in data.columns if c not in NON_FEATURES
            and canonical_feature_name(c) in wanted]
    missing = wanted - {canonical_feature_name(c) for c in kept}
    if missing:
        raise ValueError(f'These named features are not in the data: {sorted(missing)}')
    return data[[*identity, *kept]]

def select_blocks(data: pd.DataFrame, blocks=DEFAULT_BLOCKS):
    """
    Keeps the NON_FEATURES columns plus the features of the named blocks. Call it after clean_data,
    which gives every dataset the same identifier and target names.

    Selecting here rather than at merge time keeps the merged file complete and makes the feature
    set a modelling choice. Pass blocks=FEATURE_BLOCKS to keep every block. An unknown block name
    raises, since modelling on fewer features than asked for is worse than failing. A block the data
    lacks (say, one a dataset does not provide yet) is warned about. A text column in a chosen block
    raises.

    Columns in no block are dropped; build_features has none left, since add_conditions has made
    them all the conditions block. The EXCLUDED_FEATURES columns are dropped as well, whatever block
    they belong to and whether or not it was asked for.
    """
    unknown = [b for b in blocks if b not in FEATURE_BLOCKS]
    if unknown:
        raise ValueError(f'Unknown feature block(s) {unknown}; choose from {sorted(FEATURE_BLOCKS)}')
    block = {c: block_of(c) for c in data.columns if c not in NON_FEATURES}
    absent = [b for b in blocks if b not in block.values()]
    if absent:
        warnings.warn(f'No columns of feature block(s) {absent} in this data')
    selected = data[[c for c in data.columns
                     if c not in block or (block[c] in blocks and not excluded(c))]]
    # Text would otherwise crash the model's scaler deep inside fit
    text = [c for c, dtype in selected.dtypes.items() if c in block and not pd.api.types.is_numeric_dtype(dtype)]
    if text:
        raise ValueError(f'Text columns would reach the model: {text}. Encode them as numbers.')
    return selected

def add_scaffolds(data: pd.DataFrame):
    """
    Adds each molecule's Bemis-Murcko scaffold, computed from its SMILES, as SCAFFOLD_COL, so a
    scaffold split can hold out whole chemical series (see docs/PREPDATA.md). Data
    without SMILES, the internal data, is returned as it is: load_internal joins its own scaffolds on.

    A row without a structure keeps the scaffold it already carries. A SMILES RDKit cannot parse stops
    the run; a row with neither is left without one, for cv_folds to refuse.
    """
    if SMILES_COL not in data:
        return data

    def scaffold(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f'RDKit cannot parse SMILES {smiles!r}')
        # An acyclic molecule has an empty scaffold: it keeps its own SMILES as its group rather
        # than being pooled with every other chain
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or Chem.MolToSmiles(mol)

    # A missing SMILES is read as NaN, which RDKit cannot take either, so only real structures are computed
    structures = data[SMILES_COL].map(lambda smiles: isinstance(smiles, str))
    scaffolds = (data[SCAFFOLD_COL].astype(object) if SCAFFOLD_COL in data
                 else pd.Series(pd.NA, index=data.index, dtype=object))
    scaffolds.loc[structures] = data.loc[structures, SMILES_COL].map(scaffold)
    # concat rather than assign, which fragments a frame this wide
    return pd.concat([data.drop(columns=SCAFFOLD_COL, errors='ignore'), scaffolds.rename(SCAFFOLD_COL)], axis=1)
