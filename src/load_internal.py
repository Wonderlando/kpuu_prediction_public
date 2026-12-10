"""
Downloads the internal Kp,uu dataset from the project's Dropbox app folder.

The file is returned as it is, with its pKa, logD and scaffolds joined on, and never saved; preparing it
for modelling happens in src/prep_data.py, as for the public data. Credentials come from DROPBOX_APP_KEY,
DROPBOX_APP_SECRET and DROPBOX_REFRESH_TOKEN, set in the environment or in .env at the repo root.
"""
import io
import os
import warnings

import dropbox
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# The internal file, and its pKa and scaffold files (by Drug_ID, semicolon-separated) and its logD
# workbook (by Drug_ID), in the Dropbox app folder
INTERNAL_FILE = '/drugs_kpuu_features_anonymized.csv'
INTERNAL_PKA_FILE = '/drugs_kpuu_pka.csv'
INTERNAL_LOGD_FILE = '/logD_mapped_output.xlsx'
INTERNAL_SCAFFOLD_FILE = '/drugs_kpuu_scaffolds_anonymized.csv'
# The pKa file leaves a cell empty where a molecule has no acidic or no basic site. That is the pKa of an acid
# that never gives up its proton (+inf) or of a base that never takes one (-inf)
# Spelled as the file has them, like columns.RENAME, which renames these same two: change one, change both
PKA_NO_SITE = {'pKa (most acid)': np.inf, 'pKa (most basic)': -np.inf}
# Extensions load_data_from_dropbox reads with pandas' Excel reader rather than as delimited text
EXCEL_SUFFIXES = ('.xlsx', '.xlsm', '.xls')
CREDENTIALS = ('DROPBOX_APP_KEY', 'DROPBOX_APP_SECRET', 'DROPBOX_REFRESH_TOKEN')

def load_data_from_dropbox(file_path: str, sep: str = ',') -> pd.DataFrame:
    """
    Downloads a CSV or Excel file from the Dropbox app folder into a DataFrame, exactly as the file has
    it. sep applies to CSVs only; an Excel file is read from its first sheet.
    """
    # Read here rather than at import, so importing this module never touches .env
    load_dotenv(override=True)
    missing = [name for name in CREDENTIALS if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f'Missing Dropbox credentials {missing}: set them in the environment or in .env '
                           'at the repo root')
    dbx = dropbox.Dropbox(
        app_key=os.environ['DROPBOX_APP_KEY'],
        app_secret=os.environ['DROPBOX_APP_SECRET'],
        oauth2_refresh_token=os.environ['DROPBOX_REFRESH_TOKEN'],
    )
    _, response = dbx.files_download(file_path)
    content = io.BytesIO(response.content)
    if file_path.lower().endswith(EXCEL_SUFFIXES):
        return pd.read_excel(content)
    # utf-8-sig strips a byte-order mark, as for the public files
    return pd.read_csv(content, encoding='utf-8-sig', sep=sep)

def load_internal(file_path: str = INTERNAL_FILE, pka_path: str = INTERNAL_PKA_FILE,
                  logd_path: str = INTERNAL_LOGD_FILE,
                  scaffold_path: str = INTERNAL_SCAFFOLD_FILE) -> pd.DataFrame:
    """
    The internal dataset as the file has it, with the columns of its pKa, logD and scaffold files
    joined on Drug_ID, in that order. Only columns the main file lacks are joined: the scaffold file
    repeats its target and conditions, and the logD workbook repeats the pKa the pKa file already gave,
    rounded differently, so joining it after that file keeps the pKa file authoritative.

    Empty pKa cells become the infinite pKa they stand for (PKA_NO_SITE), which
    src/features.add_ionization turns into 0 ionized. That leaves NaN only for molecules a file does not list, which are warned about:
    an unknown pKa or logD is imputed by the model pipeline.
    """
    data = load_data_from_dropbox(file_path)
    extras = {pka_path: load_data_from_dropbox(pka_path, sep=';').fillna(PKA_NO_SITE),
              logd_path: load_data_from_dropbox(logd_path),
              scaffold_path: load_data_from_dropbox(scaffold_path, sep=';')}
    for path, extra in extras.items():
        unlisted = int((~data['Drug_ID'].isin(extra['Drug_ID'])).sum())
        if unlisted:
            warnings.warn(f'{unlisted} rows are not in {path}; their values from it are left missing')
        new = [c for c in extra.columns if c not in data.columns]
        data = data.merge(extra[['Drug_ID', *new]], on='Drug_ID', how='left', validate='one_to_one')
    return data

if __name__ == '__main__':
    # Shape only: the values are confidential
    data = load_internal()
    print(f'{data.shape[0]} rows x {data.shape[1]} columns')
