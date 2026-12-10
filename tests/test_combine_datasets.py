"""
Tests for src/combine_datasets.py - stacking the public and internal datasets. Both frames here are
synthetic and say nothing about the real internal data.
"""
import numpy as np
import pandas as pd
import pytest

from src.combine_datasets import build_combined_dataset
from src.columns import COMBINED_ID, ID_COL, SCAFFOLD_COL, SMILES_COL, TARGET

def public_frame():
    """What merge_sources writes: identifiers, provenance, then features, in the public spelling."""
    return pd.DataFrame({
        'Drug name': ['imipramine', 'other'],
        'Kpuu observed': [0.015, 0.5],
        'SMILES': ['CCN', 'CCO'],
        'assay_method': ['microdialysis', 'homogenate'],
        'sources': ['gulave', 'chen'],
        'physchem_MolWt': [100.0, 200.0],
        'pKa_Acidic': [9.0, np.inf],
        'ecfp4_1': [1, 0],
        'getaway_1': [0.5, 0.25],
        # A column this dataset carries but never fills, as the public file's 3D blocks do in places
        'getaway_2': [np.nan, np.nan],
    })

def internal_frame():
    """
    What load_internal returns: its own identifier, target and pKa spellings, a numeric Scaffold_ID, its
    own capitalization of the feature blocks, and a condition column the public data has no counterpart
    for. It records no assay method, as the real file does not.
    """
    return pd.DataFrame({
        'Drug_ID': ['LIT-1', 'LIT-2'],
        'Kpuu_observed': [3.52, 1.0],
        'Scaffold_ID': [7, 7],
        'RDKit_MolWt': [150.0, 250.0],
        'pKa (most acid)': [8.0, np.inf],
        'ECFP4_1': [0, 1],
        'getaway_2': [0.1, 0.2],
        'protocol_a': ['a', 'b'],
    })

def combined():
    with pytest.warns(UserWarning, match='Combining on the'):
        return build_combined_dataset(public_frame(), internal_frame())

def test_only_the_feature_columns_both_datasets_have_survive():
    """
    Identity columns are kept from either dataset, missing for the other's rows. A feature column is
    dropped both where only one dataset has it (whichever side, whatever it is called) and where both
    have it but one never fills it - which would otherwise be missing for all of that dataset's rows.
    The internal rows get the assay method they were all measured by, so that column counts as shared.
    """
    with pytest.warns(UserWarning, match=r'holistic \(1 absent, 1 empty\).*no block \(2 absent\)'):
        data = build_combined_dataset(public_frame(), internal_frame())
    # Both spellings are reconciled first - the internal RDKit_ prefix to physchem_, ECFP4_ to ecfp4_ -
    # so those columns count as shared rather than as one column per dataset
    assert data.columns.tolist() == [ID_COL, SMILES_COL, SCAFFOLD_COL, TARGET, 'assay_method', 'physchem_MolWt',
                                     'pKa_Acidic', 'ecfp4_1', COMBINED_ID]
    assert data['physchem_MolWt'].tolist() == [100.0, 200.0, 150.0, 250.0]
    assert data[SMILES_COL].isna().tolist() == [False, False, True, True]
    assert data[SCAFFOLD_COL].isna().tolist() == [True, True, False, False]

def test_combined_id_falls_back_to_the_identifier_where_there_is_no_structure():
    """The internal data is anonymized, so its rows are identified by their own ID."""
    assert combined()[COMBINED_ID].tolist() == ['CCN', 'CCO', 'LIT-1', 'LIT-2']

def test_scaffold_labels_are_strings_that_cannot_collide_with_public_scaffolds():
    """
    A numeric Scaffold_ID becomes a string before stacking, so the column has one type once
    add_scaffolds has written the public rows' scaffold SMILES into it.
    """
    scaffolds = combined()[SCAFFOLD_COL]
    assert scaffolds.dropna().tolist() == ['7', '7']
    assert not set(scaffolds.dropna()) & set(public_frame()[SMILES_COL])
