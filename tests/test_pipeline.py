"""
Smoke tests: run main.py start to finish, once on the real public data and once per path on synthetic
data (conftest.py), which needs no local data/. They check it runs and gives sane output, not that the
model is any good.
"""
import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

import main
import src.load_internal as load_internal_module
import src.prep_data as prep_data

from src.columns import DEFAULT_BLOCKS
from src.load_internal import (INTERNAL_FILE, INTERNAL_LOGD_FILE, INTERNAL_PKA_FILE,
                               INTERNAL_SCAFFOLD_FILE)
from src.features import FEATURE_SETS
from src.prep_data import KPUU_CAP, MW_RANGE, ROOT

DATA = main.MERGED_DATA
# error_vs_mahalanobis.png is here rather than below because the applicability domain it plots needs
# nothing of the estimator, so every model gets one
REPORT_FILES = {'metrics.csv', 'predictions.csv', 'true_vs_predicted.png', 'run_details.json',
                'error_vs_mahalanobis.png',
                # Permutation importance, written for any run with few enough features to measure it;
                # every run here models DEFAULT_BLOCKS, which is far inside MAX_IMPORTANCE_FEATURES
                'feature_importance.csv', 'feature_importance.png',
                # Grouped permutation importance shares that gate, so it is written with it
                'grouped_importance.csv', 'grouped_importance.png'}
# Added by a linear model that allows an out-of-fold Williams plot, such as ridge. The default
# bagged_linear does not: unregularized with more features than independent training rows
WILLIAMS_FILES = {'williams.csv', 'williams.png'}
# Added by a model whose members each predict on their own: bagging and random forests, not boosting
ENSEMBLE_FILES = {'error_vs_variance.png'}
# Added when the data carries fingerprint columns, which every fixture here does. Not in REPORT_FILES:
# a dataset without structures has none, and then the run reports a note instead of this plot
TANIMOTO_FILES = {'error_vs_tanimoto.png'}
# Added by a model SHAP has an exact explainer for: the linear models and averages of them (the default
# bagged_linear included), the forests and the boosters, but not the GP or the diffusion map
SHAP_FILES = {'shap_importance.csv', 'shap_importance.png'}

# data/ is gitignored, so skip rather than fail on a checkout without a local copy
requires_merged_data = pytest.mark.skipif(not (ROOT / DATA).exists(), reason=f'{DATA} not found')

@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Points main.py's reports/ and models/ at tmp_path; data is still read from the repo."""
    monkeypatch.setattr(main, 'ROOT', tmp_path)
    (tmp_path / 'models').mkdir()  # tracked in the repo via models/.gitkeep
    return tmp_path

def single_run(tmp_path):
    """The one report folder a run wrote, and its run_details.json."""
    (report,) = (tmp_path / 'reports').iterdir()
    return report, json.loads((report / 'run_details.json').read_text())

@requires_merged_data
def test_main_writes_report_and_model(outputs):
    """On the real data, so every real SMILES must give a scaffold."""
    with pytest.warns(UserWarning, match='No Williams plot'):  # bagged_linear's input matrix is degenerate
        main.main(['--run-name', 'smoke', '--param', 'n_estimators=2'])
    # bagged_linear is an ensemble, so the spread plot is written even though the Williams plot is not,
    # and an average of linear models has exact SHAP values, so the default run charts those too
    assert {p.name for p in (outputs / 'reports' / 'smoke').iterdir()} == (REPORT_FILES | ENSEMBLE_FILES
                                                                          | TANIMOTO_FILES | SHAP_FILES)
    assert (outputs / 'models' / 'smoke.joblib').exists()
    details = json.loads((outputs / 'reports' / 'smoke' / 'run_details.json').read_text())
    assert 'note' in details['williams']
    assert details['shap']['top_features'], 'the default model should produce SHAP values, not a note'
    assert np.isfinite(pd.read_csv(outputs / 'reports' / 'smoke' / 'metrics.csv').drop(columns='metric')).all().all()

# --------------------------------------------- main.py end to end, one run per path
def test_main_rebuilds_the_public_data_then_trains(outputs, monkeypatch, write_partitioned):
    monkeypatch.setattr(prep_data, 'ROOT', outputs)
    write_partitioned(outputs)
    main.main(['--rebuild-data', '--model', 'ridge'])
    report, details = single_run(outputs)
    assert re.fullmatch(r'\d{8}_\d{6}_public_ridge', report.name)
    assert ({p.name for p in report.iterdir()}
            == REPORT_FILES | WILLIAMS_FILES | TANIMOTO_FILES | SHAP_FILES)
    # One out-of-fold Williams row per row of X, each from the fold model that predicted it
    assert len(pd.read_csv(report / 'williams.csv')) == details['data']['rows']
    assert len(details['williams']['h_star']) == details['split']['n_folds']
    # The fixture's four physchem descriptors, the two pKa as fractions ionized, the two assay
    # methods one-hot, and the four derived quantities - which only appear now the fixture carries
    # NumHDonors, since add_derived needs it and quietly produces nothing without it. Its eight ECFP4 bits are NOT here: the fingerprint blocks are out of
    # DEFAULT_BLOCKS. The scaffolds are not among them either
    # feature_set is None here: --features was not given, so every feature in the blocks is kept
    assert details['data'] == {'dataset': 'public', 'path': DATA, 'rebuilt': True, 'blocks': list(DEFAULT_BLOCKS),
                               'feature_set': None, 'terms': [], 'kpuu_cap': KPUU_CAP,
                               'mw_range': list(MW_RANGE), 'rows': 40,
                               'unique_molecules': 40, 'features': 12}
    assert pd.read_csv(report / 'metrics.csv').columns.tolist() == ['metric', 'value', 'fold_mean', 'fold_std']

def test_main_runs_on_internal_data(outputs, monkeypatch, internal_raw, internal_pka, internal_logd,
                                    internal_scaffolds):
    files = {INTERNAL_FILE: internal_raw, INTERNAL_PKA_FILE: internal_pka, INTERNAL_LOGD_FILE: internal_logd,
             INTERNAL_SCAFFOLD_FILE: internal_scaffolds}
    monkeypatch.setattr(load_internal_module, 'load_data_from_dropbox', lambda path, sep=',': files[path])
    with pytest.warns(UserWarning, match='Dropping 1 rows'):
        main.main(['--dataset', 'internal', '--model', 'ridge'])
    report, details = single_run(outputs)
    assert re.fullmatch(r'\d{8}_\d{6}_internal_ridge', report.name)
    assert ({p.name for p in report.iterdir()}
            == REPORT_FILES | WILLIAMS_FILES | TANIMOTO_FILES | SHAP_FILES)
    # The 0 is dropped, then the rows at or above KPUU_CAP, and each row is its own group; Scaffold_ID
    # never reaches X. The fixture's four physchem descriptors, the four derived quantities, the
    # two pKa as fractions ionized, and
    # the conditions: the text one as two 0/1 columns, the numeric one as it is. Its eight ECFP4 bits
    # are not here, the fingerprint blocks being out of DEFAULT_BLOCKS, nor is its logD, logd being out too
    kept = int((internal_raw['Kpuu_observed'][1:] < KPUU_CAP).sum())  # [1:] skips the 0 the first filter drops
    assert details['data'] == {'dataset': 'internal', 'blocks': list(DEFAULT_BLOCKS),
                               'feature_set': None, 'terms': [],
                               'kpuu_cap': KPUU_CAP, 'mw_range': list(MW_RANGE), 'rows': kept,
                               'unique_molecules': kept, 'features': 13}
    # The saved model is refit on every row, not on one fold's training rows
    model = joblib.load(outputs / 'models' / f'{report.name}.joblib')
    # By name, not by position: the continuous branch gains and loses steps over time
    scaler = model[0].named_transformers_['continuous'].named_steps['standardscaler']
    assert np.max(scaler.n_samples_seen_) == kept


def test_a_named_feature_set_restricts_the_run_and_is_recorded(outputs, monkeypatch, write_partitioned):
    """--features cuts the blocks down to the named descriptors, and the run says which set it used."""
    monkeypatch.setattr(prep_data, 'ROOT', outputs)
    write_partitioned(outputs)
    main.main(['--rebuild-data', '--model', 'ridge', '--features', 'minimal'])
    _, details = single_run(outputs)
    assert details['data']['feature_set'] == 'minimal'
    # the fixture carries all three of the minimal descriptors, and nothing else survives
    assert details['data']['features'] == len(FEATURE_SETS['minimal'])


def test_a_named_feature_set_refuses_data_that_lacks_one_of_its_descriptors(
        outputs, monkeypatch, write_partitioned):
    """Modelling on two descriptors when three were asked for is worse than failing, so it raises."""
    monkeypatch.setattr(prep_data, 'ROOT', outputs)
    write_partitioned(outputs)
    monkeypatch.setitem(FEATURE_SETS, 'minimal',
                        FEATURE_SETS['minimal'] + ('physchem_NoSuchDescriptor',))
    with pytest.raises(ValueError, match='not in the data'):
        main.main(['--rebuild-data', '--model', 'ridge', '--features', 'minimal'])
