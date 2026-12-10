"""
Tests for src/prep_data.py - loading each dataset, and the preprocessing they all share.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.load_internal as load_internal_module
import src.prep_data as prep_data
from src.columns import COMBINED_ID, SCAFFOLD_COL, TARGET
from src.prep_data import (KPUU_CAP, MERGED_DATA, MW_RANGE, clean_data, cv_folds, load_data,
                           prepare_data, split_columns)

def merged_frame():
    """What merge_sources writes: identifiers, provenance, then feature columns."""
    return pd.DataFrame({
        'Drug name': ['imipramine', 'LIT-0000318', 'other'],
        'Kpuu observed': [0.015, 3.52, 0.5],
        'SMILES': ['CCN', 'CCN', 'CCO'],
        'assay_method': ['microdialysis', 'homogenate', 'brain_slice'],
        'sources': ['gulave', 'lawrenz', 'chen'],
        'physchem_MolWt': [280.0, 280.0, 400.0],
        'physchem_constant': [1.0, 1.0, 1.0],
    })

def test_provenance_and_constant_columns_are_dropped():
    """The source paper goes; the assay method stays, for the feature step to encode."""
    assert list(clean_data(merged_frame(), cap_kpuu=False).columns) == ['Drug name', 'Kpuu observed', 'SMILES',
                                                                        'assay_method', 'physchem_MolWt']

def test_rows_without_a_positive_kpuu_are_dropped_with_a_warning():
    unusable = pd.DataFrame({'Drug name': ['zero', 'missing', 'text'], 'Kpuu observed': [0.0, np.nan, '<0.001']})
    with pytest.warns(UserWarning, match=r"Dropping 3 rows .*\['zero', 'missing', 'text'\]"):
        cleaned = clean_data(pd.concat([merged_frame(), unusable], ignore_index=True), cap_kpuu=False)
    assert cleaned[TARGET].tolist() == [0.015, 3.52, 0.5]

def test_rows_repeating_a_measurement_are_averaged():
    """
    Rows alike in everything but their Kp,uu and their name are one row carrying the geometric mean of
    their Kp,uu; the row measured by another method keeps its own, though its structure and features match.
    A feature differing only in the last bits, as two sources writing one value at different precision do,
    still counts as the same value.
    """
    repeat = merged_frame().iloc[[0]].assign(**{'Drug name': 'Imipramine HCl', TARGET: 0.15, 'sources': 'morales',
                                                'physchem_MolWt': np.nextafter(280.0, 281)})
    with pytest.warns(UserWarning, match='Averaging the Kp,uu of 2 rows'):
        cleaned = clean_data(pd.concat([merged_frame(), repeat], ignore_index=True), cap_kpuu=False)
    assert cleaned[TARGET].tolist() == pytest.approx([np.sqrt(0.015 * 0.15), 3.52, 0.5])

def test_high_kpuu_rows_are_dropped_by_default_and_kept_on_request():
    """
    The cap is exclusive - exactly KPUU_CAP goes - and it runs before the constant-column check, so a
    column left with one value once those rows are gone is dropped too.
    """
    frame = merged_frame().assign(**{TARGET: [0.015, KPUU_CAP, 0.5]})
    with pytest.warns(UserWarning, match=f'Dropping 1 rows with Kp,uu >= {KPUU_CAP:g}'):
        capped = clean_data(frame)
    assert capped[TARGET].tolist() == [0.015, 0.5]
    assert clean_data(frame, cap_kpuu=False)[TARGET].tolist() == [0.015, KPUU_CAP, 0.5]

    # physchem_MolWt varies only because of the row the cap removes, so it goes with it
    narrowed = merged_frame().assign(**{TARGET: [0.015, 5.0, 0.5], 'physchem_MolWt': [300.0, 400.0, 300.0]})
    with pytest.warns(UserWarning, match='Dropping 1 rows'):
        assert 'physchem_MolWt' not in clean_data(narrowed).columns
    assert 'physchem_MolWt' in clean_data(narrowed, cap_kpuu=False).columns

def test_only_the_drug_like_molecular_weight_range_is_kept():
    """
    Rows outside MW_RANGE go, both ends included; a row whose weight is unknown is kept, since not
    knowing a feature is no evidence the molecule is out of range. mw_range=None keeps everything.
    """
    low, high = MW_RANGE
    frame = merged_frame().assign(**{TARGET: [0.5] * 3, 'physchem_MolWt': [low - 1, low, high + 1]})
    unknown = frame.iloc[[0]].assign(**{'Drug name': 'unweighed', 'physchem_MolWt': np.nan})
    frame = pd.concat([frame, unknown], ignore_index=True)

    with pytest.warns(UserWarning, match=f'Dropping 2 rows outside the {low:g}-{high:g}'):
        kept = clean_data(frame)
    assert kept['Drug name'].tolist() == ['LIT-0000318', 'unweighed']
    assert len(clean_data(frame, mw_range=None)) == 4

def test_scaffold_folds_keep_each_scaffold_in_one_fold():
    """Rows without a scaffold are refused rather than split some other way."""
    scaffolds = np.arange(40) % 8
    for train, test in cv_folds(pd.DataFrame({SCAFFOLD_COL: scaffolds})):
        assert not set(scaffolds[train]) & set(scaffolds[test])
    with pytest.raises(ValueError, match='--split random'):
        cv_folds(pd.DataFrame({SCAFFOLD_COL: [np.nan, *range(39)]}))

def test_prepare_data_hands_back_the_scaffold_of_every_row():
    """A model that cross-validates internally splits on these, so they must line up with X."""
    # Two folds because this frame holds two scaffolds, and a scaffold split needs one group per fold
    X, y, groups, folds, fingerprints, scaffolds = prepare_data(merged_frame(), n_folds=2,
                                                                cap_kpuu=False, mw_range=None)
    assert len(scaffolds) == len(X)
    assert scaffolds.notna().all()

def test_split_columns_groups_repeated_molecules_on_smiles():
    X, y, groups = split_columns(clean_data(merged_frame(), cap_kpuu=False))
    assert list(X.columns) == ['assay_method', 'physchem_MolWt']
    assert y.to_numpy() == pytest.approx(np.log10([0.015, 3.52, 0.5]))
    assert groups.tolist() == ['CCN', 'CCN', 'CCO']

def test_load_data_rebuild_rewrites_the_csv_and_leaves_the_raw_files_untouched(tmp_path, monkeypatch,
                                                                               write_partitioned):
    monkeypatch.setattr(prep_data, 'ROOT', tmp_path)
    raw_files = write_partitioned(tmp_path)
    loaded = load_data(rebuild=True)
    assert len(loaded) == 40
    pd.testing.assert_frame_equal(load_data(), loaded)
    written = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert written.pop(Path(MERGED_DATA))
    assert written == raw_files

def test_load_data_internal_calls_load_internal(monkeypatch, internal_raw):
    monkeypatch.setattr(load_internal_module, 'load_internal', lambda: internal_raw)
    assert load_data(dataset='internal') is internal_raw

def test_load_data_combined_stacks_both_datasets(tmp_path, monkeypatch, write_partitioned, internal_raw):
    """Each half is loaded by its own path through load_data, then handed to the combiner."""
    monkeypatch.setattr(prep_data, 'ROOT', tmp_path)
    write_partitioned(tmp_path)
    monkeypatch.setattr(load_internal_module, 'load_internal', lambda: internal_raw)
    with pytest.warns(UserWarning, match='Combining on the'):
        combined = load_data(dataset='combined', rebuild=True)
    assert len(combined) == len(load_data()) + len(internal_raw)
    assert COMBINED_ID in combined.columns
