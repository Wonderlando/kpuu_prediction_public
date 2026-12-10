"""
Tests for src/merge_sources.py - the merge itself and nothing downstream of it.

Frames are built by hand rather than read from data/, so these run on a fresh clone.
"""
import numpy as np
import pandas as pd
import pytest

from src.merge_sources import (LINEAR_TARGET, LOG_TARGET, META_COLS, OUT_NAME, OUT_SMILES,
                               OUT_TARGET, SOURCE_ASSAY, UNKNOWN_ASSAY, Mislabelled, add_pka,
                               assay_method, drop_exact_duplicates, repair_mislabelled,
                               stack_sources, to_linear_kpuu, to_output_schema, write_merged_dataset)

def make_frame(names, smiles, values, target=LINEAR_TARGET, feature=None):
    """A minimal source frame: identifiers, a target and one feature column."""
    return pd.DataFrame({
        'Drug': names,
        'SMILES': smiles,
        'SMILES_std': smiles,
        target: values,
        'physchem_MolWt': feature if feature is not None else [100.0] * len(names),
    })

def merge(frames):
    """The pipeline build_merged_dataset runs, on in-memory frames."""
    return to_output_schema(drop_exact_duplicates(stack_sources(frames)))

# --------------------------------------------------------------- source to assay method
@pytest.mark.parametrize('source', sorted(SOURCE_ASSAY))
def test_every_source_resolves_from_its_file_name_and_its_key(source):
    """
    Covers all six sources, both ways they get named.

    assay_method takes either form because load_sources passes a path while callers and tests
    usually pass the short key; source_key normalises the two to the same thing.
    """
    expected = SOURCE_ASSAY[source]
    assert assay_method(source) == expected
    assert assay_method(f'{source.capitalize()}_et_al.csv') == expected

def test_the_methods_assigned_are_the_ones_the_papers_used():
    """Spot-check against docs/LOADDATA.md, so a wrong edit to SOURCE_ASSAY fails loudly."""
    assert assay_method('gulave') == 'microdialysis'
    assert assay_method('chen') == 'brain_slice'
    assert assay_method('lawrenz') == assay_method('kosugi') == assay_method('giang') == 'homogenate'
    # Morales mixes all three methods without recording which, so it cannot be assigned one
    assert assay_method('morales') == UNKNOWN_ASSAY

def test_an_unlisted_source_warns_instead_of_failing():
    """
    Kept deliberately: ~300 internal samples are due around November 2026, and this is the
    mechanism that lets a new file merge, labelled honestly, without a code change.
    """
    with pytest.warns(UserWarning, match='No assay method recorded'):
        assert assay_method('some_new_paper') == UNKNOWN_ASSAY

# --------------------------------------------------------------- target scale
def test_log_target_is_converted_with_power_of_ten():
    """Using exp() here is the defect that corrupted 57 rows of the supplied merge."""
    out = to_linear_kpuu(make_frame(['Thiopental'], ['CCC'], [0.186044], target=LOG_TARGET))
    assert LOG_TARGET not in out.columns
    assert out[LINEAR_TARGET].iloc[0] == pytest.approx(1.5348, rel=1e-4)
    assert out[LINEAR_TARGET].iloc[0] != pytest.approx(np.exp(0.186044), rel=1e-4)

def test_linear_target_passes_through_unchanged():
    assert to_linear_kpuu(make_frame(['a'], ['CCC'], [0.25]))[LINEAR_TARGET].iloc[0] == pytest.approx(0.25)

def test_an_unusable_target_is_rejected_rather_than_silently_logged():
    with pytest.raises(ValueError, match='positive'):
        to_linear_kpuu(make_frame(['a'], ['CCC'], [0.0]))
    with pytest.raises(ValueError, match='No target column'):
        to_linear_kpuu(pd.DataFrame({'Drug': ['a'], 'SMILES_std': ['CCC']}))

# --------------------------------------------------------------- pKa
def test_pka_is_joined_to_each_source_by_position():
    """
    By position, because names repeat within a paper; the names are checked, ignoring how a line break inside one
    is written.
    """
    frames = {'lawrenz': make_frame(['x', 'x', 'NFPS\r\nacid'], ['CCO', 'CCO', 'CCN'], [0.66, 3.05, 1.0])}
    sheet = pd.DataFrame({'Drug': ['x', 'x', 'NFPS\nacid'], 'pKa_Acidic': [12.0, 12.0, 4.0], 'pKa_Basic': [8.0, 8.0, 3.0]})
    assert add_pka(frames, {'lawrenz': sheet})['lawrenz']['pKa_Acidic'].tolist() == [12.0, 12.0, 4.0]
    with pytest.raises(ValueError, match='same order'):
        add_pka(frames, {'lawrenz': sheet.iloc[::-1]})

# --------------------------------------------------------------- mislabelled structures
def test_a_row_carrying_another_molecules_structure_is_repaired_from_a_source_that_has_it_right():
    """
    The structure and everything computed from it come from the donor; the name and the Kp,uu the paper
    reported stay. A file no longer showing the fault is left alone, with a warning.
    """
    entry = (Mislabelled('morales', 'Mesoridazine', 'Methotrexate', 'giang'),)
    frames = {
        # Mesoridazine wrongly carries the structure, and so the features, of this file's methotrexate
        'morales': make_frame(['Mesoridazine', 'Methotrexate'], ['MTX', 'MTX'], [0.1, 0.0061], feature=[454.4, 454.4]),
        'giang': make_frame(['Mesoridazine'], ['MESO'], [0.269], feature=[386.6]),
    }
    with pytest.warns(UserWarning, match="Repaired 'Mesoridazine'"):
        repaired = repair_mislabelled(frames, entry)['morales']
    assert repaired.loc[0, ['Drug', LINEAR_TARGET]].tolist() == ['Mesoridazine', 0.1]
    assert repaired.loc[0, ['SMILES_std', 'physchem_MolWt']].tolist() == ['MESO', 386.6]
    # the row it was confused with, and the donor's own measurement, are untouched
    assert repaired.loc[1, LINEAR_TARGET] == 0.0061
    assert frames['giang']['kpuu'].tolist() == [0.269]

    corrected = {**frames, 'morales': make_frame(['Mesoridazine', 'Methotrexate'], ['MESO', 'MTX'], [0.1, 0.0061])}
    with pytest.warns(UserWarning, match='no longer carries'):
        assert repair_mislabelled(corrected, entry)['morales']['SMILES_std'].tolist() == ['MESO', 'MTX']

# --------------------------------------------------------------- duplicate handling
def test_exact_duplicates_collapse_and_record_both_sources():
    """Same structure, same Kp,uu, same method carries no extra information."""
    merged = merge({'kosugi': make_frame(['Bupropion'], ['CCO'], [2.0]),
                    'lawrenz': make_frame(['LIT-0000842'], ['CCO'], [2.0])})
    assert len(merged) == 1
    assert merged['sources'].iloc[0] == 'kosugi+lawrenz'

def test_measurements_that_differ_are_all_kept():
    """The headline rule: nothing is averaged and no method is preferred."""
    merged = merge({
        'gulave': make_frame(['imipramine'], ['CCN'], [0.015]),    # microdialysis
        'giang': make_frame(['Imipramine'], ['CCN'], [3.388]),     # homogenate, differs in value
        'lawrenz': make_frame(['LIT-0000318'], ['CCN'], [3.52]),   # homogenate, differs again
    })
    assert len(merged) == 3
    assert sorted(merged[OUT_TARGET]) == pytest.approx([0.015, 3.388, 3.52])
    assert set(merged['assay_method']) == {'microdialysis', 'homogenate'}

def test_the_same_value_by_two_methods_is_not_a_duplicate():
    """The method is part of what a row says, so it is part of the duplicate key."""
    merged = merge({'gulave': make_frame(['a'], ['CCO'], [0.5]),
                    'lawrenz': make_frame(['a'], ['CCO'], [0.5])})
    assert len(merged) == 2

def test_repeats_within_one_source_are_kept_when_they_differ():
    """Lawrenz measures some compounds twice; both measurements survive."""
    merged = merge({'lawrenz': make_frame(['x', 'x'], ['CCO', 'CCO'], [0.66, 3.05])})
    assert sorted(merged[OUT_TARGET]) == pytest.approx([0.66, 3.05])

# --------------------------------------------------------------- output
def test_output_schema_leads_with_the_columns_prep_data_expects():
    merged = merge({'gulave': make_frame(['a', 'b'], ['CCO', 'CCN'], [0.1, 0.2])})
    assert list(merged.columns[:3]) == [OUT_NAME, OUT_TARGET, OUT_SMILES]
    assert list(merged.columns[3:3 + len(META_COLS)]) == list(META_COLS)
    # the per-paper files carry a raw SMILES too; only the canonical one survives
    assert not merged.columns.duplicated().any()
    assert merged[OUT_SMILES].tolist() == ['CCO', 'CCN']

def test_the_merge_adds_nothing_derived_from_the_target():
    """Anything computed from the merged data belongs downstream, not in the merge."""
    merged = merge({'gulave': make_frame(['a', 'b'], ['CCO', 'CCN'], [0.1, 0.2])})
    assert list(merged.columns) == [OUT_NAME, OUT_TARGET, OUT_SMILES, *META_COLS, 'physchem_MolWt']

def test_written_file_reloads_unchanged(tmp_path):
    merged = merge({'gulave': make_frame(['a', 'b'], ['CCO', 'CCN'], [0.1, 0.2])})
    path = write_merged_dataset(merged, tmp_path / 'sub' / 'merged.csv')
    # utf-8-sig so it round-trips through prep_data.load_data, which reads with that encoding
    reloaded = pd.read_csv(path, encoding='utf-8-sig')
    assert list(reloaded.columns) == list(merged.columns)
    assert len(reloaded) == len(merged)
