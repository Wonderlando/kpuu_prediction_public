"""
Combines the per-paper datasets in data/partitioned/ into one dataset.

A molecule measured twice keeps both rows, whatever the values and whatever assay method. Only EXACT duplicates are dropped -
same structure, same Kp,uu, same method - because those carry no extra information.

Why. The sources do not all measure the same physical quantity. Microdialysis samples unbound
drug in brain extracellular fluid (Kp,uu,BBB); homogenate methods report whole-brain unbound
concentration (Kp,uu,brain), which includes intracellular drug. For the same molecule the two
can differ by more than two orders of magnitude - imipramine is 0.015 by microdialysis and about
3.5 by homogenate. Rather than ranking the methods and discarding the loser, every measurement
is kept and labelled with its method in `assay_method`, so a model can condition on it, stratify
by it, or be restricted to one method.

Consequences to be aware of when modelling:
  - The same structure appears on several rows, so an ungrouped split puts the same molecule on
    both sides. The `groups` returned by src/prep_data.split_columns identify repeats.
  - Rows can share a structure, and therefore identical features, while carrying different
    targets. That disagreement is real - it is the measurement spread - and sets a floor on
    achievable error.
"""
import warnings
from collections import namedtuple
from pathlib import Path

import pandas as pd

from src.columns import ASSAY_COL, ID_COL, SMILES_COL, SOURCES_COL, TARGET

# The per-paper files' canonical structure, the key molecules are matched on
STRUCTURE_KEY = 'SMILES_std'
LINEAR_TARGET = 'kpuu'
LOG_TARGET = 'logkpuu'

# A row whose structure is another molecule's: `drug` in `source` carries the structure that same
# file gives `impostor`, so its features and pKa - all computed from the structure - describe the
# wrong molecule. `donor` is the source to take the right structure, and everything derived from
# it, from. repair_mislabelled checks the fault is still there before changing anything
Mislabelled = namedtuple('Mislabelled', 'source drug impostor donor')
# The rows found so far. Morales lists each of its 154 drugs once, and exactly two of its structures
# are duplicates - these. Mesoridazine (a phenothiazine, C21H26N2OS2) carries methotrexate's
# C20H22N8O5; Selegiline (C13H17N) carries sertraline's C17H17Cl2N, written as the same SMILES string
# in both rows. No stereochemistry relates either pair. The Kp,uu belongs to the name, not to the
# structure: Morales's Selegiline reads 1.08 where selegiline measures 1.072 and 1.08 elsewhere and
# sertraline 1.27 to 2.82. Giang lists both drugs with the right structure. Drop an entry once its
# source file is corrected - repair_mislabelled warns when one no longer applies
MISLABELLED = (
    Mislabelled('morales', 'Mesoridazine', 'Methotrexate', 'giang'),
    Mislabelled('morales', 'Selegiline', 'Sertraline', 'giang'),
)

# Output schema, from src/columns.py so one name is defined once. META_COLS records where each row
# came from and how it was measured; the source is dropped before modelling.
OUT_NAME, OUT_TARGET, OUT_SMILES = ID_COL, TARGET, SMILES_COL
META_COLS = (ASSAY_COL, SOURCES_COL)

# Known measurement methods.
ASSAY_METHODS = ('microdialysis', 'brain_slice', 'homogenate', 'mixed_or_unknown')
UNKNOWN_ASSAY = 'mixed_or_unknown'

# Verified against each paper's methods section; the quotes are tabulated in docs/LOADDATA.md.
SOURCE_ASSAY = {
    # Gulave 2025: "we utilized Kp,uu,BBB values obtained exclusively through microdialysis"
    'gulave': 'microdialysis',
    # Chen 2011: in vivo Kp,brain with Vu,brain "determined in vitro in brain slices"
    'chen': 'brain_slice',
    # Kosugi 2021: rat plasma and brain homogenate equilibrium dialysis
    'kosugi': 'homogenate',
    # Lawrenz 2023: "Brain tissue binding was measured in CD-1 mouse brain homogenate"
    'lawrenz': 'homogenate',
    # Ta & Leong 2025 (filed as Giang): "values measured using the homogenate method"
    'giang': 'homogenate',
    # Morales 2024 mixes all three methods and does not record which was used per compound.
    'morales': UNKNOWN_ASSAY,
}

# Predicted pKa, relative to the folder the per-paper folder sits in (data/): one sheet per paper, named like its
# file, listing the same drugs in the same order
PKA_FILE = 'additions/pka_predictions.xlsx'

def source_key(path: str | Path) -> str:
    """
    Normalises a per-paper file name to a key, so the assay lookup does not depend on exact
    spelling: 'Chen_et_al.csv', 'chen.csv' and 'Kosugi_et_al.csv' give 'chen', 'chen', 'kosugi'.
    """
    stem = Path(path).stem.lower()
    for suffix in ('_et_al', '-et-al', ' et al'):
        stem = stem.replace(suffix, '')
    return stem.strip('_- ')

def assay_method(source: str) -> str:
    """
    Measurement method for a source. Unknown sources get UNKNOWN_ASSAY and a warning, so a new
    dataset is labelled honestly rather than silently assigned a method it may not have used.
    """
    key = source_key(source)
    if key not in SOURCE_ASSAY:
        warnings.warn(
            f'No assay method recorded for source {key!r}; labelling it {UNKNOWN_ASSAY!r}. '
            f'Add it to SOURCE_ASSAY in src/merge_sources.py.'
        )
        return UNKNOWN_ASSAY
    return SOURCE_ASSAY[key]

def to_linear_kpuu(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Puts the target on the linear scale in a column named LINEAR_TARGET.

    Chen and Ta & Leong publish log10 Kp,uu, the others publish it linearly. Which one a file
    uses is read from its columns rather than assumed per source. The back-transform is 10**x;
    using exp() here is the defect that corrupted 57 rows of the previously supplied merge.
    """
    frame = frame.copy()
    has_log, has_linear = LOG_TARGET in frame.columns, LINEAR_TARGET in frame.columns
    if has_log and has_linear:
        raise ValueError(f'Both {LOG_TARGET!r} and {LINEAR_TARGET!r} present; cannot tell which is authoritative')
    if has_log:
        frame[LINEAR_TARGET] = 10 ** frame[LOG_TARGET].astype(float)
        frame = frame.drop(columns=[LOG_TARGET])
    elif not has_linear:
        raise ValueError(f'No target column: expected {LINEAR_TARGET!r} or {LOG_TARGET!r}')
    frame[LINEAR_TARGET] = frame[LINEAR_TARGET].astype(float)
    if frame[LINEAR_TARGET].isna().any() or (frame[LINEAR_TARGET] <= 0).any():
        raise ValueError('Kp,uu values must be present and positive')
    return frame

def load_sources(directory: str | Path, pattern: str = '*.csv') -> dict[str, pd.DataFrame]:
    """
    Loads every per-paper file in a directory, keyed by source. Targets are converted to the
    linear scale on the way in, so callers never see the mixed scales.
    """
    directory = Path(directory)
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f'No files matching {pattern!r} in {directory}')
    # utf-8-sig strips the byte-order mark some of these files carry
    return {source_key(p): to_linear_kpuu(pd.read_csv(p, encoding='utf-8-sig')) for p in paths}

def load_pka(path: str | Path) -> dict[str, pd.DataFrame]:
    """
    The pKa predictions, keyed by source like load_sources: sheet 'kosugi_et_al' gives 'kosugi'. Empty, with a
    warning, if the file is missing, so a local copy of data/ without it still merges, just without pKa.
    """
    path = Path(path)
    if not path.exists():
        warnings.warn(f'No pKa file at {path}; merging without pKa')
        return {}
    return {source_key(sheet): frame for sheet, frame in pd.read_excel(path, sheet_name=None).items()}

def add_pka(frames: dict[str, pd.DataFrame], pka: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Adds each source's pKa columns to its own rows, before anything is stacked or deduplicated.

    A sheet has drug names but no structures, and names are not a key (a paper can list one drug twice), so rows
    are joined by position. That the sheet lists the same drugs in the same order as its file is checked on the
    names, ignoring whitespace: Giang's NFPS breaks its name with \\r\\n in one file and \\n in the other.

    A source without a sheet is an error rather than a column of missing pKa that could pass for real values.
    drop_exact_duplicates keeps one row of each duplicate, which is only safe if rows sharing a structure have the
    same features, so a structure given different pKa by different sources is warned about.
    """
    if not pka:
        return frames

    def names(column):
        return column.astype(str).str.split().str.join(' ').to_numpy()

    joined, added = {}, []
    for source, frame in frames.items():
        if source not in pka:
            raise ValueError(f'No sheet for source {source!r} in the pKa file; add one')
        sheet = pka[source]
        if len(sheet) != len(frame) or (names(sheet['Drug']) != names(frame['Drug'])).any():
            raise ValueError(f'The pKa sheet for {source!r} does not list the same drugs in the same order as its file')
        values = sheet.drop(columns='Drug').set_index(frame.index)
        joined[source] = pd.concat([frame, values], axis=1)
        added.append(values.assign(**{STRUCTURE_KEY: frame[STRUCTURE_KEY]}))

    by_structure = pd.concat(added).groupby(STRUCTURE_KEY)
    # Differences in the last digits (the workbook's sheets differ by ~1e-15) are noise, not disagreement
    conflicting = ((by_structure.max() - by_structure.min()) > 1e-6).any(axis=1)
    if conflicting.any():
        warnings.warn(f'{conflicting.sum()} structure(s) have different pKa in different sources, e.g. '
                      f'{conflicting.index[conflicting][:3].tolist()}; rows sharing a structure should share features')
    return joined

def repair_mislabelled(frames: dict[str, pd.DataFrame], mislabelled=MISLABELLED) -> dict[str, pd.DataFrame]:
    """
    Gives each row in MISLABELLED the structure it should have, and with it every column computed
    from the structure - the features and the pKa - copied from the source that has the drug right.
    The name, the Kp,uu and the measurement stay as the paper reported them.

    A row is only changed while it still carries the impostor's structure, so a file corrected
    upstream is left alone, with a warning saying the entry can go.
    """
    frames = dict(frames)
    for source, drug, impostor, donor in mislabelled:
        missing = [key for key in (source, donor) if key not in frames]
        if missing:
            warnings.warn(f'Cannot repair {drug!r}: no source {missing[0]!r} in this merge')
            continue
        frame, donor_frame = frames[source], frames[donor]
        bad = frame.index[frame['Drug'] == drug]
        carried = frame.index[frame['Drug'] == impostor]
        right = donor_frame.index[donor_frame['Drug'] == drug]
        if not len(bad) == len(carried) == len(right) == 1:
            warnings.warn(f'Cannot repair {drug!r} in {source!r}: matched {len(bad)} row(s) to repair, '
                          f'{len(carried)} for {impostor!r} and {len(right)} in {donor!r}, and each must match one')
            continue
        bad, carried, right = bad[0], carried[0], right[0]

        if frame.at[bad, STRUCTURE_KEY] != frame.at[carried, STRUCTURE_KEY]:
            warnings.warn(f"{drug!r} in {source!r} no longer carries {impostor!r}'s structure; it was corrected "
                          f'upstream, so drop its MISLABELLED entry in src/merge_sources.py')
            continue
        # Everything but what the paper measured: the structure and every column derived from it
        derived = [c for c in donor_frame.columns if c in frame.columns and c not in ('Drug', LINEAR_TARGET)]
        stale = [c for c in frame.columns if c not in donor_frame.columns]
        if stale:
            warnings.warn(f'{len(stale)} column(s) of {drug!r} in {source!r} are not in {donor!r} and keep '
                          f"{impostor!r}'s values, e.g. {stale[:3]}")
        frame = frame.copy()
        frame.loc[bad, derived] = donor_frame.loc[right, derived]
        frames[source] = frame
        warnings.warn(f"Repaired {drug!r} in {source!r}: it carried {impostor!r}'s structure, so its structure, "
                      f'features and pKa now come from {donor!r}; its Kp,uu is unchanged')
    return frames

def stack_sources(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Concatenates the per-paper frames, tagging each row with its source and measurement method.
    No rows are combined or dropped here.
    """
    tagged = []
    for source, frame in frames.items():
        frame = frame.copy()
        frame['source'] = source
        frame[ASSAY_COL] = assay_method(source)
        tagged.append(frame)
    return pd.concat(tagged, ignore_index=True)

def drop_exact_duplicates(stacked: pd.DataFrame) -> pd.DataFrame:
    """
    Drops rows that are exact duplicates: same structure, same Kp,uu and same measurement method.
    Those carry no information beyond the row already kept, so one is retained and the sources
    that agreed are recorded in `sources`.

    Everything else stays. Two rows for one molecule with different Kp,uu are both kept, even
    when they come from the same source. So are two rows with the same Kp,uu measured by
    different methods, because the method is part of what the row says.

    Features are not compared directly: they are derived from the structure and were verified
    identical across sources for every shared structure, so matching on the structure is
    equivalent and far cheaper than comparing thousands of columns. pKa, which comes from a
    separate file, is checked when add_pka joins it.
    """
    key = [STRUCTURE_KEY, LINEAR_TARGET, ASSAY_COL]
    sources = (stacked.groupby(key, sort=False)['source']
               .agg(lambda s: '+'.join(sorted(set(s)))).rename(SOURCES_COL))
    deduped = stacked.drop_duplicates(subset=key, keep='first').copy()
    return deduped.merge(sources, on=key, how='left')

def to_output_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Renames identifiers to the project's column names and orders the columns.

    The per-paper files carry both a raw 'SMILES' and the canonical 'SMILES_std'. Only the
    canonical one is kept, and it becomes 'SMILES' in the output - so the raw column is dropped
    first, otherwise the rename would produce two columns with the same name.
    """
    frame = frame.drop(columns=[c for c in ('SMILES', 'source') if c in frame.columns])
    frame = frame.rename(columns={'Drug': OUT_NAME, LINEAR_TARGET: OUT_TARGET,
                                  STRUCTURE_KEY: OUT_SMILES})
    ordered = [OUT_NAME, OUT_TARGET, OUT_SMILES, *META_COLS]
    missing = [c for c in ordered if c not in frame.columns]
    if missing:
        raise ValueError(f'Merged frame is missing expected columns: {missing}')
    return frame[[*ordered, *[c for c in frame.columns if c not in ordered]]]

def build_merged_dataset(directory: str | Path, pattern: str = '*.csv') -> pd.DataFrame:
    """
    Builds the merged dataset from the per-paper files in a directory.

    Loads each source, converts its target to linear Kp,uu, adds its pKa from PKA_FILE, repairs the
    rows whose structure is another molecule's (MISLABELLED), stacks them with their measurement
    method and drops exact duplicates. One row per distinct (structure, Kp,uu, method) combination.

    This is the whole merge. Anything derived from the merged data belongs downstream: X/y in
    src/prep_data.py, feature selection and ionization from pKa in src/features.py.
    """
    directory = Path(directory)
    frames = repair_mislabelled(add_pka(load_sources(directory, pattern), load_pka(directory.parent / PKA_FILE)))
    return to_output_schema(drop_exact_duplicates(stack_sources(frames)))

def write_merged_dataset(frame: pd.DataFrame, path: str | Path) -> Path:
    """
    Writes the merged dataset to CSV, creating the parent folder if needed.

    utf-8-sig writes a byte-order mark at the start of the file. src/prep_data.load_data reads
    with the same encoding so the mark is stripped again rather than ending up glued to the
    first column name, and Excel uses it to detect UTF-8 instead of mangling accented names.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig')
    return path

def merge_summary(merged: pd.DataFrame, stacked: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per measurement method: how many rows and distinct molecules it contributed, and
    their Kp,uu range.
    """
    summary = (merged.groupby(ASSAY_COL)
               .agg(rows=(OUT_TARGET, 'size'),
                    molecules=(OUT_SMILES, 'nunique'),
                    kpuu_min=(OUT_TARGET, 'min'),
                    kpuu_median=(OUT_TARGET, 'median'),
                    kpuu_max=(OUT_TARGET, 'max'))
               .reindex([m for m in ASSAY_METHODS if m in set(merged[ASSAY_COL])]))
    if stacked is not None:
        summary['rows_before_dedup'] = stacked.groupby(ASSAY_COL).size()
    return summary.reset_index()

if __name__ == '__main__':
    # Builds without writing. Run from the repo root as python -m src.merge_sources, so that the src.*
    # imports resolve; python main.py --build-data writes data/merged_sources.csv
    merged = build_merged_dataset(Path(__file__).resolve().parents[1] / 'data' / 'partitioned')
    print(f'{merged.shape[0]} rows x {merged.shape[1]} columns ({merged[OUT_SMILES].nunique()} distinct molecules)')
    print(merge_summary(merged).to_string(index=False))
