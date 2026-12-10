"""
Tests for src/load_internal.py - downloading the internal data. The Dropbox client is faked.
"""
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.load_internal as load_internal_module
from src.load_internal import (CREDENTIALS, INTERNAL_FILE, INTERNAL_LOGD_FILE, INTERNAL_PKA_FILE,
                               INTERNAL_SCAFFOLD_FILE, load_internal)

def as_excel(frame):
    """The frame as the bytes of a one-sheet workbook, like the logD file on Dropbox."""
    book = io.BytesIO()
    frame.to_excel(book, index=False)
    return book.getvalue()

def test_load_internal_returns_the_file_as_it_is_with_its_pka_logd_and_scaffolds(monkeypatch, internal_raw, internal_pka,
                                                                                 internal_logd, internal_scaffolds):
    # utf-8-sig writes a byte-order mark, which must not end up in the first column name
    files = {INTERNAL_FILE: internal_raw.to_csv(index=False).encode('utf-8-sig'),
             INTERNAL_PKA_FILE: internal_pka.to_csv(index=False, sep=';').encode('utf-8-sig'),
             INTERNAL_LOGD_FILE: as_excel(internal_logd),
             INTERNAL_SCAFFOLD_FILE: internal_scaffolds.to_csv(index=False, sep=';').encode('utf-8-sig')}

    class FakeDropbox:
        def __init__(self, **credentials):
            pass

        def files_download(self, path):
            return None, SimpleNamespace(content=files[path])

    monkeypatch.setattr(load_internal_module.dropbox, 'Dropbox', FakeDropbox)
    for name in CREDENTIALS:
        monkeypatch.setenv(name, 'dummy')
    with pytest.warns(UserWarning, match='1 rows are not in'):
        data = load_internal()
    pd.testing.assert_frame_equal(data[internal_raw.columns], internal_raw)
    # Only what the main file lacks is joined: the scaffold file's repeated target is not
    assert data.columns.tolist() == [*internal_raw.columns, 'pKa (most acid)', 'pKa (most basic)',
                                     'LogD (pH 7.40)', 'Scaffold_ID']
    assert data['Scaffold_ID'].tolist() == internal_scaffolds['Scaffold_ID'].tolist()
    # An empty cell is a site the molecule lacks; an unlisted molecule's pKa is unknown
    pka = data.set_index('Drug_ID')[['pKa (most acid)', 'pKa (most basic)']]
    assert pka.loc[1].tolist() == [np.inf, -np.inf]
    assert pka.loc[40].isna().all()
    # The logD workbook repeats the pKa more coarsely, and joining it must not overwrite the pKa file's
    pd.testing.assert_series_equal(data['pKa (most basic)'].iloc[:len(internal_pka)],
                                   internal_pka['pKa (most basic)'].fillna(-np.inf), check_names=False)
    # A blank logD is unknown, like an unlisted molecule's, and is left for the model pipeline to impute
    logd = data.set_index('Drug_ID')['LogD (pH 7.40)']
    assert logd.loc[[2, 40]].isna().all() and logd.notna().sum() == len(internal_logd) - 1

def test_missing_credentials_are_named():
    with pytest.raises(RuntimeError, match='DROPBOX_APP_KEY'):
        load_internal()
