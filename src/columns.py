"""
What the columns are called, which feature block each belongs to, and normalize_columns, which brings
any dataset to those names.

The vocabulary every other module shares.
"""
import pandas as pd

ID_COL = 'Drug name'
SMILES_COL = 'SMILES'
TARGET = 'Kpuu observed'
# The chemical series a molecule belongs to, which a scaffold split keeps in one fold: computed from
# SMILES by features.add_scaffolds for the public data, joined on by load_internal for the internal data.
# A label to group molecules by, never a feature
SCAFFOLD_COL = 'Scaffold_ID'
# The molecule a row measures, where one dataset identifies molecules by structure and the other by its
# own ID: added by combine_datasets.combined_id. A label to group by, never a feature
COMBINED_ID = 'molecule_id'
# Columns that identify a row, its structure or its series, and the target: carried along, never features
NON_FEATURES = (ID_COL, SMILES_COL, SCAFFOLD_COL, TARGET, COMBINED_ID)

# The pKa columns, which features.add_ionization turns into the fraction ionized. Keep the pka_ prefix:
# it is what puts them, and the ionized columns named after them, in the pka block
PKA_ACIDIC, PKA_BASIC = 'pKa_Acidic', 'pKa_Basic'

# Measured logD at blood pH, which the internal data has its own file for. Keep the logd_ prefix: it is
# what puts the column in the logd block, which is not a default block, so a run asks for it with
# --blocks ... logd. Unlike the logD proxies both datasets already carry, this one is not MolLogP again:
# it accounts for how much of the molecule is ionized at that pH
LOGD = 'logd_pH7.4'

# Molecular weight, which clean_data filters on to keep the drug-like range. Both datasets carry it:
# normalize_columns has already rewritten the internal RDKit_MolWt to this spelling
MOLWT_COL = 'physchem_MolWt'

# The internal files' names for the identifier, the target, the pKa and logD, renamed to the ones above
RENAME = {'Drug_ID': ID_COL, 'Kpuu_observed': TARGET, 'pKa (most acid)': PKA_ACIDIC, 'pKa (most basic)': PKA_BASIC,
          'LogD (pH 7.40)': LOGD}

# How a row was measured, and the paper(s) it came from: both written by the merge. clean_data drops the
# source, since a new molecule has none; the assay method stays, and is the one measurement condition the
# public and internal data have in common
ASSAY_COL = 'assay_method'
SOURCES_COL = 'sources'
# The prefix features.add_conditions gives the measurement conditions it turns into features
CONDITION_PREFIX = 'condition_'

# Feature blocks by the prefixes of their column names, matched ignoring case: the internal file
# writes the same blocks in capitals (ECFP4_7), calls its physchem descriptors RDKit_*, and names
# the holistic shape scalars in full (PBF, RadiusOfGyration) rather than pbf_0, rog_0
FEATURE_BLOCKS = {
    'physchem': ('physchem_', 'rdkit_'),
    'ecfp4': ('ecfp4_',),
    'ecfp6': ('ecfp6_',),
    'fcfp4': ('fcfp4_',),
    'rdkitfp': ('rdkitfp_',),
    'atompair': ('atompair_',),
    'torsion': ('torsion_',),
    'pubchem': ('pubchem_',),
    'maccs': ('maccs_',),
    'holistic': ('getaway_', 'morse_', 'rdf_', 'autocorr2d_', 'whim_', 'autocorr3d_',
                 'pbf', 'asphericity', 'eccentricity', 'inertialshape', 'npr1',
                 'npr2', 'pmi1', 'pmi2', 'pmi3', 'rog_', 'radiusofgyration', 'spherocity'),
    'xtb': ('xtb_',),
    'logd': ('logd_',),
    'pka': ('pka_',),
    # Quantities computed from the supplied descriptors by features.add_derived
    'derived': ('derived_',),
    # How a value was measured rather than what the molecule is: made by add_conditions
    'conditions': (CONDITION_PREFIX,),
}
# Feature columns dropped from whichever block they fall in, however the blocks are chosen: a
# descriptor whose scale makes it unusable rather than merely unhelpful. RDKit's Ipc (information
# content) grows exponentially with molecular size, so across the public data it runs from 3.0e5 to
# 1.5e12 - a five-million-fold range - and one large molecule ends up with a leverage thousands of
# times h*. Any model that inverts a design matrix or fits a kernel lengthscale is then dragged by
# whichever fold holds that row: with Ipc in, ridge, lasso and the Gaussian process all score worse
# than predicting the mean, and dropping it returns all three to their usual range. Random forest
# does not move either way, which is the tell. (Measured on the internal data; the figures are
# confidential and deliberately not recorded here.) Nothing is lost: AvgIpc is the same
# quantity over a 1.4-fold range and is kept. Matched case-insensitively, as the block prefixes are.
EXCLUDED_FEATURES = ('physchem_ipc',)

# The blocks a model uses unless told otherwise. Add any of the others back with --blocks.
# holistic is left out: it is 1104 of the 3163 columns it would add, only the public dataset has it,
# and dropping it scored better (ridge +0.106 R2, random forest +0.017) and brought the Williams h*
# back into range.
# The fingerprint blocks (ecfp4, maccs and the rest) are left out too, so a default run models the
# descriptors rather than substructure bits. Note this does NOT make every default column continuous:
# add_conditions one-hot encodes assay_method into 0/1 indicators, and parts of physchem are counts
# that happen to be 0/1 on a given dataset. features.continuous_features is what decides that, and it
# decides it per dataset rather than per block.
DEFAULT_BLOCKS = ('physchem', 'pka', 'derived', 'conditions')

# Prefixes that are two names for one block, mapped to the one canonical_feature_name keeps: the internal
# file calls its RDKit physchem descriptors RDKit_MolWt where the public merge calls them physchem_MolWt.
# Needed in addition to FEATURE_BLOCKS because a block's prefixes are not all aliases of each other - the
# holistic ones name genuinely different descriptor families, which must not be renamed into one another
PREFIX_ALIASES = {'rdkit_': 'physchem_'}
# Whole names that are two names for one column, where no prefix relates them: the holistic block's
# single-value shape descriptors. The public merge writes each as <abbreviation>_0, the internal file
# writes the descriptor's full name, and neither is the other plus a suffix, so a prefix alias cannot
# reconcile them. Keyed by the lowercased internal name, mapped to the public spelling
NAME_ALIASES = {
    'pbf': 'pbf_0', 'asphericity': 'asphericity_0', 'eccentricity': 'eccentricity_0',
    'inertialshapefactor': 'inertialshape_0', 'npr1': 'npr1_0', 'npr2': 'npr2_0',
    'pmi1': 'pmi1_0', 'pmi2': 'pmi2_0', 'pmi3': 'pmi3_0',
    'radiusofgyration': 'rog_0', 'spherocityindex': 'spherocity_0',
}
# Every block prefix, longest first so a prefix that starts with another still matches itself
BLOCK_PREFIXES = tuple(sorted({p for prefixes in FEATURE_BLOCKS.values() for p in prefixes},
                              key=len, reverse=True))

# The fingerprint the Tanimoto applicability domain compares molecules with (see
# evaluate.held_out_tanimoto). One named block rather than whichever blocks a run happens to model:
# the domain is a property of the chemistry, so it must not change when --blocks does, and a default
# run models no fingerprint at all. A dataset without these columns simply gets no Tanimoto domain
FINGERPRINT_BLOCK = 'ecfp4'

def block_columns(data: pd.DataFrame, block: str) -> pd.DataFrame:
    """
    The columns of data belonging to one feature block, in their existing order; empty if it has none.

    Selected by what the data actually carries, never by dataset: a dataset that has no such columns
    gets an empty frame, and the caller decides what that means.
    """
    return data[[column for column in data.columns if block_of(column) == block]]

def block_of(column: str):
    """
    The feature block a column belongs to (see FEATURE_BLOCKS), or None if its prefix is in no block.
    """
    name = column.lower()
    return next((block for block, prefixes in FEATURE_BLOCKS.items() if name.startswith(prefixes)), None)

def canonical_feature_name(column: str) -> str:
    """
    A feature column's name written the one way: the whole name where the datasets name it unrelatedly
    (NAME_ALIASES), otherwise its block prefix as FEATURE_BLOCKS spells it, or as PREFIX_ALIASES maps it.
    So ECFP4_7 and ecfp4_7 are one column, as are RDKit_MolWt and physchem_MolWt, and RadiusOfGyration
    and rog_0. The rest of the name is unchanged.
    """
    name = column.lower()
    if name in NAME_ALIASES:
        return NAME_ALIASES[name]
    prefix = next((p for p in BLOCK_PREFIXES if name.startswith(p)), None)
    if prefix is None:
        return column
    return f'{PREFIX_ALIASES.get(prefix, prefix)}{column[len(prefix):]}'

def normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Gives every dataset the same column names: whitespace stripped, the identifier, target and pKa
    renamed to the shared spelling (RENAME), every feature block written the one way
    (canonical_feature_name). The first step of clean_data; applying it twice changes nothing.
    """
    # The original supplied file spells the target 'Kpuu observed ' with a trailing space
    data = data.rename(columns=str.strip).rename(columns=RENAME)
    # Left alone: the pKa in particular start with the pka block's prefix, and add_ionization looks them
    # up by name. Everything else is a feature column, whose block prefix is what the datasets differ in
    explicit = {*NON_FEATURES, PKA_ACIDIC, PKA_BASIC}
    renamed = data.rename(columns=lambda column: column if column in explicit else canonical_feature_name(column))
    # Two spellings of one feature in one file would silently become two columns of the same name
    duplicated = renamed.columns[renamed.columns.duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f'Normalizing the column names of this data would give several columns the same name: '
                         f'{duplicated}. It spells one feature in more than one way; see canonical_feature_name.')
    return renamed
