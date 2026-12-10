"""
Tests for src/features.py - the feature step between clean_data and the split.
"""
import numpy as np
import pandas as pd
import pytest

from src.columns import DEFAULT_BLOCKS, FEATURE_BLOCKS, SCAFFOLD_COL, SMILES_COL, block_of
from src.features import (EXPANSIONS, FEATURE_SETS, PH_LYSOSOME, add_conditions, add_derived,
                          add_expansions, add_ionization, add_scaffolds, continuous_features, logd,
                          select_blocks, select_named)

def test_pka_becomes_the_fraction_ionized_at_ph_7_4():
    """Henderson-Hasselbalch; an infinite pKa (no such site) gives 0 and an unknown one stays missing."""
    ionized = add_ionization(pd.DataFrame({'pKa_Acidic': [7.4, 4.4, np.inf], 'pKa_Basic': [9.4, -np.inf, np.nan]}))
    assert ionized['pKa_Acidic_ionized_pH7.4'].tolist() == pytest.approx([0.5, 1 / (1 + 10 ** -3), 0.0])
    assert ionized['pKa_Basic_ionized_pH7.4'].tolist() == pytest.approx([1 / (1 + 10 ** -2), 0.0, np.nan], nan_ok=True)
    assert not {'pKa_Acidic', 'pKa_Basic'} & set(ionized.columns)

def test_columns_outside_the_blocks_become_condition_features():
    """Found by rule, not by name: text is one-hot encoded, numbers are kept; identifiers and block columns stay."""
    frame = pd.DataFrame({SMILES_COL: ['C', 'CC', 'CCC'], 'physchem_MolWt': [1.0, 2.0, 3.0],
                          'assay_method': ['homogenate', 'microdialysis', 'homogenate'], 'dose': [1.0, 3.0, 1.0]})
    with pytest.warns(UserWarning, match=r"\['assay_method', 'dose'\]"):
        encoded = add_conditions(frame)
    assert encoded.columns.tolist() == [SMILES_COL, 'physchem_MolWt', 'condition_dose',
                                        'condition_assay_method_homogenate', 'condition_assay_method_microdialysis']
    assert encoded['condition_assay_method_homogenate'].tolist() == [1, 0, 1]

def test_select_blocks_keeps_the_chosen_blocks_in_either_naming():
    """
    Public names (physchem_) and internal ones (RDKit_, ECFP4_) both count; a chosen block the data lacks is
    warned about; unknown block names and text in a chosen block fail loudly.
    """
    frame = pd.DataFrame({'Drug name': ['a'], 'Kpuu observed': [1.0], 'SMILES': ['C'], 'physchem_MolWt': [1.0],
                          'RDKit_TPSA': [1.0], 'ECFP4_1': [1], 'ecfp6_1': [0]})
    with pytest.warns(UserWarning, match=r"\['holistic'\]"):
        kept = select_blocks(frame, ['physchem', 'ecfp4', 'holistic'])
    assert list(kept.columns) == ['Drug name', 'Kpuu observed', 'SMILES', 'physchem_MolWt', 'RDKit_TPSA', 'ECFP4_1']
    with pytest.raises(ValueError, match='Unknown'):
        select_blocks(frame, ['nonsense'])
    with pytest.raises(ValueError, match='physchem_Lab'):
        select_blocks(frame.assign(physchem_Lab='A'), ['physchem'])

def test_scaffolds_are_computed_only_where_there_is_a_structure():
    """A row with no SMILES keeps the scaffold it came with, so combined data gets one for every row."""
    frame = pd.DataFrame({SMILES_COL: ['Cc1ccccc1', None], SCAFFOLD_COL: [None, '7']})
    assert add_scaffolds(frame)[SCAFFOLD_COL].tolist() == ['c1ccccc1', '7']
def test_holistic_matches_both_the_public_and_internal_shape_scalar_names():
    """
    The public file writes pbf_0 / rog_0, the internal one PBF / RadiusOfGyration. FEATURE_BLOCKS lists
    both spellings on purpose - 'rog_' and 'radiusofgyration' are the same scalar, not a stray entry.
    """
    for column in ('pbf_0', 'rog_0', 'getaway_1', 'PBF', 'RadiusOfGyration', 'Asphericity'):
        assert block_of(column) == 'holistic', column
    assert 'holistic' not in DEFAULT_BLOCKS

def test_expansions_square_and_interact_only_the_continuous_features():
    """
    Bits are left alone, one assay method is held out as the reference level so the design stays
    non-singular, and the interaction is the product of the descriptor and its indicator.
    """
    frame = pd.DataFrame({'Drug name': ['a', 'b', 'c'], 'Kpuu observed': [1.0, 2.0, 3.0],
                          'physchem_MolLogP': [2.0, -1.0, 4.0], 'ecfp4_1': [0, 1, 1],
                          'condition_assay_method_homogenate': [1, 0, 0],
                          'condition_assay_method_microdialysis': [0, 1, 1]})
    assert continuous_features(frame) == ['physchem_MolLogP']

    squared = add_expansions(frame, ['squared'])
    assert squared['physchem_MolLogP_sq'].tolist() == [4.0, 1.0, 16.0]
    assert 'ecfp4_1_sq' not in squared

    both = add_expansions(frame, EXPANSIONS)
    # homogenate sorts first, so it is the reference level and only microdialysis gets a column
    assert 'physchem_MolLogP_x_homogenate' not in both
    assert both['physchem_MolLogP_x_microdialysis'].tolist() == [0.0, -1.0, 4.0]

    assert add_expansions(frame, []).equals(frame)
    with pytest.raises(ValueError, match='Unknown term'):
        add_expansions(frame, ['cubed'])

def test_scaffolds_group_analogues_and_keep_acyclic_molecules_apart():
    smiles = ['Cc1ccccc1', 'Clc1ccccc1', 'c1ccc2ccccc2c1', 'CCN', 'CCO']
    scaffolds = add_scaffolds(pd.DataFrame({SMILES_COL: smiles}))[SCAFFOLD_COL].tolist()
    assert scaffolds[0] == scaffolds[1] == 'c1ccccc1' and scaffolds[2] != scaffolds[0]
    assert scaffolds[3:] == ['CCN', 'CCO']


def _derived_frame(**overrides):
    """A two-row frame carrying everything add_derived is built from."""
    base = {'physchem_MolLogP': [3.0, 1.0], 'physchem_TPSA': [60.0, 100.0],
            'physchem_MolWt': [300.0, 450.0], 'physchem_NumHDonors': [0.0, 3.0],
            'pKa_Acidic': [np.inf, 4.0], 'pKa_Basic': [9.4, -np.inf]}
    return pd.DataFrame({**base, **overrides})

def test_logd_discounts_log_p_by_how_ionized_the_molecule_is():
    """A base well above blood pH is almost entirely ionized, so log D falls far below log P."""
    frame = _derived_frame()
    values = logd(frame)
    # Row 0: a base at pKa 9.4 is 100:1 protonated at pH 7.4, so log D = log P - log10(1 + 10**2)
    assert values[0] == pytest.approx(3.0 - np.log10(1 + 10 ** 2))
    # Row 1: an acid at pKa 4.0 is likewise ionized at pH 7.4
    assert values[1] == pytest.approx(1.0 - np.log10(1 + 10 ** 3.4))
    # A molecule with neither site keeps log P untouched
    neutral = _derived_frame(pKa_Acidic=[np.inf, np.inf], pKa_Basic=[-np.inf, -np.inf])
    assert logd(neutral).tolist() == pytest.approx([3.0, 1.0])

def test_lysosomal_trapping_holds_bases_and_ignores_everything_else():
    """The pH-partition term is positive for a base and zero for a molecule with no basic site."""
    out = add_derived(_derived_frame())
    strong, none = out['derived_lysosomal_trapping']
    assert strong > 1.0          # a pKa 9.4 base concentrates heavily at pH 5
    assert none == pytest.approx(0.0)
    # It is the ratio of ionized fractions between the two pH values, not a free parameter
    expected = np.log10((1 + 10 ** (9.4 - PH_LYSOSOME)) / (1 + 10 ** (9.4 - 7.4)))
    assert strong == pytest.approx(expected)

def test_cns_mpo_stays_within_its_six_point_range_and_prefers_the_cns_like_molecule():
    out = add_derived(_derived_frame())
    mpo = out['derived_cns_mpo']
    assert ((mpo >= 0) & (mpo <= 6)).all()
    # Row 0 is small, mid-polarity and has no donors; row 1 is heavier with three donors
    assert mpo[0] > mpo[1]

def test_derived_columns_are_in_the_derived_block_and_in_the_default_run():
    out = add_derived(_derived_frame())
    new = [c for c in out.columns if c.startswith('derived_')]
    assert len(new) == 4
    assert {block_of(c) for c in new} == {'derived'}
    assert 'derived' in DEFAULT_BLOCKS

def test_add_derived_is_skipped_rather_than_failing_when_a_column_is_missing():
    """A dataset without the descriptors they are built from gets an empty block, not an error."""
    frame = _derived_frame().drop(columns=['physchem_TPSA'])
    with pytest.warns(UserWarning, match='No derived features'):
        out = add_derived(frame)
    assert not [c for c in out.columns if c.startswith('derived_')]


# --------------------------------------------------------------- named feature sets
def named_frame():
    """A frame in the internal file's naming, so the canonical matching is exercised."""
    return pd.DataFrame({
        'Drug name': ['a', 'b', 'c'],
        'Kpuu observed': [0.1, 0.2, 0.3],
        'RDKit_TPSA': [40.0, 60.0, 80.0],        # physchem_TPSA under the other spelling
        'RDKit_MolWt': [250.0, 300.0, 350.0],
        'RDKit_NumHDonors': [1, 2, 3],
        'RDKit_MolLogP': [2.0, 3.0, 4.0],        # not in the minimal set
        'ecfp4_7': [0, 1, 0],
    })

def test_select_named_keeps_only_the_named_features():
    kept = select_named(named_frame(), 'minimal')
    features = [c for c in kept.columns if c not in ('Drug name', 'Kpuu observed')]
    # three descriptors, matched through the alias: the set names them physchem_*, the data RDKit_*
    assert sorted(features) == ['RDKit_MolWt', 'RDKit_NumHDonors', 'RDKit_TPSA']

def test_select_named_keeps_the_identifier_and_target():
    kept = select_named(named_frame(), 'minimal')
    assert 'Drug name' in kept.columns and 'Kpuu observed' in kept.columns

def test_select_named_without_a_set_changes_nothing():
    frame = named_frame()
    pd.testing.assert_frame_equal(select_named(frame, None), frame)

def test_select_named_accepts_an_explicit_list():
    kept = select_named(named_frame(), ['physchem_TPSA'])
    assert [c for c in kept.columns if c.startswith('RDKit')] == ['RDKit_TPSA']

def test_select_named_raises_when_a_named_feature_is_absent():
    """Modelling on fewer features than asked for is worse than failing."""
    with pytest.raises(ValueError, match='not in the data'):
        select_named(named_frame().drop(columns='RDKit_TPSA'), 'minimal')

def test_minimal_set_is_the_three_the_study_settled_on():
    assert FEATURE_SETS['minimal'] == ('physchem_TPSA', 'physchem_MolWt', 'physchem_NumHDonors')

def test_select_blocks_drops_the_excluded_descriptors():
    """
    Ipc spans a five-million-fold range and wrecks the leverage of any linear model, so it goes
    whatever block is asked for; AvgIpc, the same quantity normalized, stays. See EXCLUDED_FEATURES.
    """
    frame = pd.DataFrame({'Drug name': ['a'], 'Kpuu observed': [1.0], 'SMILES': ['C'],
                          'physchem_MolWt': [1.0], 'physchem_Ipc': [1e12], 'physchem_AvgIpc': [2.8],
                          'RDKit_Ipc': [1e12]})
    kept = select_blocks(frame, ['physchem']).columns.tolist()
    assert 'physchem_Ipc' not in kept and 'RDKit_Ipc' not in kept
    assert 'physchem_AvgIpc' in kept and 'physchem_MolWt' in kept
    # Still gone when every block is asked for, not just the default ones
    assert 'physchem_Ipc' not in select_blocks(frame, FEATURE_BLOCKS).columns
