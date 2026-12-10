"""
Tests for src/columns.py - the column names every dataset is brought to.
"""
import pandas as pd
import pytest

from src.columns import normalize_columns

def test_normalize_columns_gives_every_dataset_the_same_names():
    """
    The internal spellings of the identifier, target, pKa and logD become the public ones, and every
    feature block is written the one way - the RDKit_ prefix as physchem_, ECFP4_ in the case FEATURE_BLOCKS uses -
    so one name means one column in every dataset. A file spelling one feature both ways fails loudly.
    """
    internal = pd.DataFrame({'Drug_ID ': ['a'], 'Kpuu_observed': [1.0], 'pKa (most basic)': [9.0],
                             'LogD (pH 7.40)': [2.5], 'RDKit_MolWt': [100.0], 'ECFP4_1': [1]})
    assert normalize_columns(internal).columns.tolist() == ['Drug name', 'Kpuu observed', 'pKa_Basic',
                                                            'logd_pH7.4', 'physchem_MolWt', 'ecfp4_1']
    with pytest.raises(ValueError, match='physchem_MolWt'):
        normalize_columns(pd.DataFrame({'RDKit_MolWt': [1.0], 'physchem_MolWt': [2.0]}))

def test_the_holistic_shape_scalars_reconcile_to_one_name():
    """
    The datasets name the single-value 3D descriptors unrelatedly - the public merge by abbreviation and
    index, the internal file by the descriptor's full name - so no prefix relates them and they are
    reconciled by whole name (NAME_ALIASES). Otherwise they count as unshared and drop out of a
    combined run, although holistic is a default block.
    """
    pairs = [('PBF', 'pbf_0'), ('Asphericity', 'asphericity_0'), ('Eccentricity', 'eccentricity_0'),
             ('InertialShapeFactor', 'inertialshape_0'), ('NPR1', 'npr1_0'), ('NPR2', 'npr2_0'),
             ('PMI1', 'pmi1_0'), ('PMI2', 'pmi2_0'), ('PMI3', 'pmi3_0'),
             ('RadiusOfGyration', 'rog_0'), ('SpherocityIndex', 'spherocity_0')]
    internal = pd.DataFrame({name: [1.0] for name, _ in pairs})
    public = pd.DataFrame({name: [1.0] for _, name in pairs})
    assert normalize_columns(internal).columns.tolist() == normalize_columns(public).columns.tolist()
