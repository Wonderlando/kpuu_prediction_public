"""
Stacks the public and internal datasets into one table, the step src/prep_data.load_data runs for
dataset='combined'. 

  - Stack first, so clean_data runs once on the stacked dataset.
  - Keep only the feature columns both datasets have and both fill.
"""
import warnings

import pandas as pd

from src.columns import (ASSAY_COL, COMBINED_ID, ID_COL, NON_FEATURES, SCAFFOLD_COL, SMILES_COL, block_of,
                         normalize_columns)

# Every internal measurement is brain homogenate
# The one fact about the internal data asserted here rather than read from it: delete it if a later version
# of the file mixes methods and brings its own column.
INTERNAL_ASSAY_METHOD = 'homogenate'

def build_combined_dataset(public: pd.DataFrame, internal: pd.DataFrame) -> pd.DataFrame:
    """
    The two datasets stacked: the identifier, target and scaffold columns either one has, then the
    feature columns both have and both fill, then COMBINED_ID.
    """
    public, internal = (scaffolds_as_labels(normalize_columns(frame)) for frame in (public, internal))
    internal = with_assay_method(internal)
    identity = [c for c in NON_FEATURES if c in public.columns or c in internal.columns]
    # Carrying the name is not enough: clean_data cannot drop a column that is empty on one side later,
    # because its constant-column test ignores missing values
    filled = [{c for c in frame.columns[frame.notna().any()]} for frame in (public, internal)]
    shared = [c for c in public.columns
              if c in internal.columns and c not in identity and all(c in f for f in filled)]
    warn_dropped(public, internal, keeping=[*identity, *shared])

    columns = [*identity, *shared]
    stacked = pd.concat([frame.reindex(columns=columns) for frame in (public, internal)], ignore_index=True)
    # concat rather than assign, which fragments a frame this wide
    return pd.concat([stacked, combined_id(stacked).rename(COMBINED_ID)], axis=1)

def with_assay_method(internal: pd.DataFrame) -> pd.DataFrame:
    """
    Labels the internal rows with the method they were all measured by (INTERNAL_ASSAY_METHOD)
    """
    if ASSAY_COL in internal.columns:
        return internal
    # concat rather than assign, which fragments a frame this wide
    labels = pd.Series(INTERNAL_ASSAY_METHOD, index=internal.index, name=ASSAY_COL)
    return pd.concat([internal, labels], axis=1)

def combined_id(data: pd.DataFrame) -> pd.Series:
    """
    Identifies a row's molecule across both datasets: its structure where there is one, the dataset's own
    identifier otherwise.
    """
    if SMILES_COL not in data.columns:
        return data[ID_COL]
    # astype(object) so a dataset without any SMILES (an all-NaN float column) still fills from the identifier
    return data[SMILES_COL].astype(object).fillna(data[ID_COL])

def scaffolds_as_labels(data: pd.DataFrame) -> pd.DataFrame:
    """
    Makes SCAFFOLD_COL a string, so numeric labels and scaffold SMILES stack into one type. Done before
    stacking, while an integer label is still an integer.
    """
    if SCAFFOLD_COL not in data.columns:
        return data
    labels = data[SCAFFOLD_COL].map(lambda label: label if pd.isna(label) else str(label))
    return data.assign(**{SCAFFOLD_COL: labels})

def warn_dropped(public: pd.DataFrame, internal: pd.DataFrame, keeping) -> None:
    """
    Warns per block how many columns were dropped and why: `absent` where only one dataset has it,
    `empty` where both have it but one never fills it.
    """
    columns = {'public': set(public.columns), 'internal': set(internal.columns)}
    dropped = (columns['public'] | columns['internal']) - set(keeping)
    if not dropped:
        return
    by_block = {}
    for column in dropped:
        reason = 'absent' if column not in columns['public'] & columns['internal'] else 'empty'
        counts = by_block.setdefault(block_of(column) or 'no block', {})
        counts[reason] = counts.get(reason, 0) + 1
    summary = ', '.join(f'{block} ({", ".join(f"{n} {reason}" for reason, n in sorted(counts.items()))})'
                        for block, counts in sorted(by_block.items()))
    warnings.warn(f'Combining on the {len(keeping)} columns the datasets share and both fill; dropping '
                  f'{len(dropped)} that only one of them has (absent) or only one of them fills (empty), '
                  f'by block: {summary}')
