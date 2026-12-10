"""
Shared test setup: no test reaches Dropbox or reads .env, and the fixtures below are synthetic data.
"""
import numpy as np
import pandas as pd
import pytest

import src.load_internal as load_internal_module
from src.load_internal import CREDENTIALS
from src.merge_sources import PKA_FILE
from src.prep_data import PARTITIONED_DATA

class NoNetwork:
    def __init__(self, **credentials):
        raise AssertionError('a test tried to build a real Dropbox client')

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may read the real .env, see real credentials or build a real Dropbox client."""
    monkeypatch.setattr(load_internal_module, 'load_dotenv', lambda *args, **kwargs: False)
    monkeypatch.setattr(load_internal_module.dropbox, 'Dropbox', NoNetwork)
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)

def synthetic_features(rng, n):
    """Continuous descriptors (one value missing) and fingerprint bits."""
    # A molecular weight inside clean_data's MW_RANGE, so the fixtures exercise that filter rather
    # than its "no such column" branch, and no row is dropped for it
    features = {'RDKit_MolWt': rng.uniform(250, 600, n),
                'RDKit_MolLogP': rng.normal(2, 1, n), 'RDKit_TPSA': rng.normal(80, 20, n),
                **{f'ECFP4_{i}': rng.integers(0, 2, n) for i in range(8)}}
    # The third of features.FEATURE_SETS['minimal']: without it a named feature set cannot be
    # exercised at all, and features.add_derived silently produces nothing (it needs the donor
    # count). Drawn from its own generator so the shared rng sequence above is left untouched -
    # taking values from `rng` here would shift every later draw and change unrelated rows.
    features['RDKit_NumHDonors'] = np.random.default_rng(1).integers(0, 4, n).astype(float)
    features['RDKit_TPSA'][2] = np.nan
    return features

@pytest.fixture
def internal_raw():
    """
    A stand-in for the internal file: its identifier and target names, two made-up measurement
    conditions (text and numeric) that fit no feature block, and random features; 40 rows, one Kp,uu
    of 0. It says nothing about the real data.
    """
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({
        'Drug_ID': np.arange(1, 41),
        'Kpuu_observed': 10 ** np.linspace(-2, 1, 40),
        'protocol_a': rng.choice(['a', 'b'], 40),
        'protocol_b': rng.choice([1.0, 2.0], 40),
        **synthetic_features(rng, 40),
    })
    raw.loc[0, 'Kpuu_observed'] = 0.0
    return raw

@pytest.fixture
def internal_pka():
    """
    A stand-in for the internal pKa file: made-up values for all Drug_IDs of internal_raw but the last, with empty
    cells where a molecule has no such site (Drug_ID 1 has neither).
    """
    rng = np.random.default_rng(0)
    pka = pd.DataFrame({'Drug_ID': np.arange(1, 40), 'pKa (most acid)': rng.uniform(2, 12, 39),
                        'pKa (most basic)': rng.uniform(2, 11, 39)})
    pka.loc[::3, 'pKa (most acid)'] = np.nan
    pka.loc[::5, 'pKa (most basic)'] = np.nan
    return pka

@pytest.fixture
def internal_logd(internal_pka):
    """
    A stand-in for the internal logD workbook: a made-up LogD for the Drug_IDs of internal_pka, one of them
    blank, and that file's pKa repeated at a coarser rounding, as there.
    """
    rng = np.random.default_rng(1)
    logd = internal_pka.round(1).assign(**{'LogD (pH 7.40)': rng.uniform(-3, 7, len(internal_pka))})
    logd.loc[1, 'LogD (pH 7.40)'] = np.nan
    return logd

@pytest.fixture
def internal_scaffolds(internal_raw):
    """A stand-in for the internal scaffold file: a made-up Scaffold_ID per row, and the target repeated, as there."""
    return internal_raw[['Drug_ID', 'Kpuu_observed']].assign(Scaffold_ID=np.arange(40) // 4)

@pytest.fixture
def write_partitioned():
    """
    Writes two per-paper files (one log10 by homogenate, one linear by microdialysis) under
    <root>/data/partitioned, and their pKa workbook beside it; returns every file's bytes, keyed by
    its path relative to root. The 40 molecules are real structures on 5 ring scaffolds, so a
    scaffold split works.
    """
    def write(root):
        rng = np.random.default_rng(0)
        folder = root / PARTITIONED_DATA
        folder.mkdir(parents=True)
        (folder.parent / PKA_FILE).parent.mkdir(parents=True)
        with pd.ExcelWriter(folder.parent / PKA_FILE) as workbook:
            for paper, target in [('Giang_et_al', 'logkpuu'), ('Gulave_et_al', 'kpuu')]:
                # A 3- to 7-membered carbon ring with a chain ending in O (Giang) or N (Gulave)
                smiles = [f'C1{"C" * (i % 5 + 1)}C1{"C" * (i // 5)}{"O" if paper == "Giang_et_al" else "N"}'
                          for i in range(20)]
                log_kpuu = rng.normal(-1, 0.5, 20)
                pd.DataFrame({'Drug': smiles, 'SMILES': smiles, 'SMILES_std': smiles,
                              target: log_kpuu if target == 'logkpuu' else 10 ** log_kpuu,
                              **synthetic_features(rng, 20)}).to_csv(folder / f'{paper}.csv', index=False)
                # Sheet names need not match the file names' case, as in the real workbook
                pd.DataFrame({'Drug': smiles, 'pKa_Acidic': rng.uniform(3, 13, 20),
                              'pKa_Basic': rng.uniform(3, 9, 20)}).to_excel(workbook, sheet_name=paper.lower(),
                                                                            index=False)
        return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    return write
