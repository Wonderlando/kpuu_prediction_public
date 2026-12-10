# Loading the data

> **Keep this file in step with the code.** If you change how data is merged, loaded or combined,
> update it in the same pull request. [PIPELINE.md](PIPELINE.md) is the overview;
> [PREPDATA.md](PREPDATA.md) picks up where this file ends.

`prep_data.load_data` is the one entry point, called by `main.py` before `prepare_data`. Everything
here happens before a single feature is built.

```mermaid
flowchart TD
    subgraph public["--dataset public"]
        C[("data/partitioned/*.csv<br/>six per-paper files")]
        K[("data/additions/<br/>pka_predictions.xlsx")]
        MS["merge_sources.py<br/><i>linear scale · pKa · assay_method · drop exact duplicates</i>"]
        MF[("data/merged_sources.csv")]
        C --> MS
        K --> MS
        MS --> MF
    end

    subgraph internal["--dataset internal"]
        D[("Dropbox app folder<br/>data + pKa + scaffolds · confidential")]
        LI["load_internal.py<br/><i>download, join on Drug_ID</i>"]
        D --> LI
    end

    C2["combine_datasets.py<br/><i>normalize names, keep shared columns</i>"]

    MF --> C2
    LI --> C2
    C2 --> P["prep_data.prepare_data"]
    MF -.-> P
    LI -.-> P
```

Solid arrows are `--dataset combined`; the dotted ones are a public or internal run going straight to
`prepare_data`. The public file is read with `encoding='utf-8-sig'` (byte-order mark); `rebuild=True`
works only for the default path, since the merge writes one file and any other would be left stale;
and `load_internal` is imported inside the function, so a public run needs neither Dropbox nor its
credentials.

## The merge (`src/merge_sources.py`)

Run it with `python main.py --build-data` (rebuild and exit) or `--rebuild-data` (rebuild, then
train). It keeps every feature column the per-paper files carry, plus their pKa; which blocks a model
uses is chosen downstream by [`select_blocks`](PREPDATA.md#feature-blocks-select_blocks).

| Step | What it does | Why |
|---|---|---|
| `load_sources` | Reads each CSV, puts the target on the **linear** scale | Chen and Giang publish log10, the rest linear. The back-transform is `10**x`; `exp()` is what corrupted 57 rows of the originally supplied file. The scale is read from the file's columns, never assumed. |
| `load_pka` + `add_pka` | Adds each paper's pKa to its own rows, before anything is combined | See [pKa](#pka). |
| `stack_sources` | Tags each row with `source` and `assay_method`, then concatenates | The sources do not measure the same quantity, so a value only means something alongside its method. |
| `drop_exact_duplicates` | Drops rows identical in **structure + Kp,uu + assay method** | A second copy of one measurement adds nothing. Anything differing in any of the three is kept, including two measurements that disagree. |
| `to_output_schema` | Renames identifiers to `Drug name` / `Kpuu observed` / `SMILES`, orders columns | Names come from `src/columns.py`. |

The merge itself prefers no method and averages nothing: it adds only `assay_method`, `sources` and
the pKa, never anything computed from the target. Measurements that repeat one another are averaged
further downstream, by `clean_data` — see
[Repeated measurements](PREPDATA.md#repeated-measurements) — so the merged file keeps every
measurement as it was reported.

`sources` records which paper(s) a row came from: where two papers reported an identical (structure,
Kp,uu, method) triple, `drop_exact_duplicates` collapses them into one row and joins both names with
`+` rather than silently preferring one. `clean_data` then drops the column — a new molecule has no
source, and once the assay method is out of it what remains is lab identity, confounded with chemistry.

**Column spellings.** `stack_sources` concatenates on raw names, so two sources spelling one feature
differently would not join; each spelling becomes a column missing for every other file's rows. The
six current files agree exactly, so this does not bite today. When a seventh arrives: a difference
`normalize_columns` can reconcile surfaces as a duplicate-column error from `clean_data`, but a
difference only *after* the block prefix passes silently as two half-empty columns.

## The internal data (`src/load_internal.py`)

Run it with `python main.py --dataset internal`. Needs `DROPBOX_APP_KEY`, `DROPBOX_APP_SECRET` and
`DROPBOX_REFRESH_TOKEN`, in the environment or `.env`. The file's issues are analysed in
the condition columns themselves.

`load_internal` downloads the file and its pKa and scaffold files **into memory** and joins them on
`Drug_ID`, taking from each only the columns the main file lacks. A molecule a file does not list gets
missing values, with a warning. `Scaffold_ID` is a `NON_FEATURES` column: it stays in the prepared
data for the scaffold split to group chemical series, but never reaches `X`. The experimental
conditions fit no feature block, so [`features.add_conditions`](PREPDATA.md#add_conditions) turns them
into the conditions block without any pipeline code naming them.

**Run outputs are confidential.** The raw file is never saved, but an internal run writes Drug_IDs and
values to `reports/<run>/` and a fitted imputer holding scaled training descriptors to
`models/<run>.joblib`. Both are gitignored; do not share them, and keep internal counts and values out
of committed files like this one.

## The combined dataset

`src/combine_datasets.py`, via `python main.py --dataset combined`. Reads both datasets, so it needs
the Dropbox credentials and its outputs are confidential too.

`build_combined_dataset` stacks the two **before** `clean_data`, and that order is the point. Whether
a column is constant depends on which rows you look at, so a fingerprint bit that varies in only one
dataset would be dropped from one frame, kept in the other, and missing for every row of the first.

| Step | What it does | Why |
|---|---|---|
| `normalize_columns` | One spelling per column, in both frames | The intersection compares names, so `RDKit_MolWt` and `physchem_MolWt` must already be one name. Without it the intersection is whatever the two files spell alike by luck — and it is computed, not asserted, so the loss would be silent. |
| `scaffolds_as_labels` | Makes `Scaffold_ID` a string | One dataset labels scaffolds with numbers, the other with scaffold SMILES. The two kinds share no value, so no scaffold group spans both datasets. |
| `with_assay_method` | Labels internal rows `homogenate` unless the file brings its own method column | The one condition both datasets record, so the only `conditions` feature that means the same on both sides. |
| intersection | Keeps feature columns **both** datasets have **and both fill**, plus identifier/target/scaffold columns **either** has | Below. |
| `combined_id` | Adds `molecule_id`: the structure where there is one, the dataset's identifier otherwise | Neither dataset's own identifier covers both. |

**Only shared, filled columns survive.** Keeping a column one dataset lacks leaves it missing for all
of that dataset's rows, which lets the model tell the datasets apart from the missingness pattern and
makes the KNN imputer fill a whole dataset's values from the other's molecules. Carrying the *name* is
not enough: `clean_data` cannot catch a column one dataset never fills, since its constant-column test
ignores missing values. `build_combined_dataset` warns each run which blocks lost columns, how many,
and whether each was `absent` (one dataset lacks it) or `empty` (one never fills it).

`logd` and `xtb` survive not at all, because the datasets name those columns differently rather than
merely spelling them differently — but neither is in `DEFAULT_BLOCKS` and nothing is lost: `logd` is
identical to `physchem_MolLogP`, which survives, and `xtb` is empty in both. The holistic block's
eleven shape descriptors are named that way too but are not redundant, so they are reconciled by whole
name (`NAME_ALIASES`). Any further unrelated naming needs an entry there or is lost silently.

No rule here names a column only the internal data has. Its other conditions go the way of any column
one dataset lacks — a real loss of experimental information, and the price of not handing the model a
dataset flag.

What to watch for:
- **`assay_method` now means three things.** It already meant the method and, for three of the four
  public methods, the paper ([Assay methods](#assay-methods)); now `homogenate` also covers every
  internal row. Check whether a combined model leans on it far harder than either dataset alone did.
- **A molecule in both datasets cannot be recognized as one.** The internal data is anonymized and has
  no structures to match on, so it counts twice and sits in two scaffold groups — the split would put
  it on both sides of a fold. The size of this is unknowable from our side.
- **The scaffold split protects the halves unevenly.** Public rows group by Bemis-Murcko scaffold,
  internal rows by their own file's label, which is finer and so a weaker guard. Fold sizes come out
  uneven.
- **Different protocols, and `--blocks` without `conditions` removes the only feature marking which.**
  The caveats in [EVALUATION.md](EVALUATION.md#what-to-watch-for-when-modelling) apply to each half.

## pKa

Each dataset has its own pKa file, kept separate from the features and joined on every run, so a new
version just replaces the file. Both give the most acidic and most basic pKa per molecule. What the
feature step does with them is in [PREPDATA.md](PREPDATA.md#add_ionization).

| | Public | Internal |
|---|---|---|
| File | `data/additions/pka_predictions.xlsx`, one sheet per paper (sheet names matched like file names) | `drugs_kpuu_pka.csv` on Dropbox, semicolon-separated |
| Joined by | `merge_sources.add_pka`, per paper and before stacking, **by position** — a sheet has names but no structures, and names repeat within a paper. Names must match row by row or the merge stops. | `load_internal`, on `Drug_ID` |
| No such site | every molecule has both (a non-acid gets a high acidic pKa) | empty cell, stored as +inf (acid) / -inf (base) |
| Unknown | — | NaN, with a warning |

The merge stops if a paper has no sheet, and warns if one structure gets different pKa from different
papers (`drop_exact_duplicates` assumes rows sharing a structure share features). Without the file at
all it warns and merges without pKa.

**The public basic pKa look too low.** This is a known problem and is currently WIP. None is above 8.62, although many CNS drugs are amines with pKa
9–10.5 (propranolol: predicted 7.93, literature ~9.5), so the fraction protonated is understated — no
public row comes out more than 99% protonated. The acidic values look right. Nothing says the internal
file used the same predictor, so check before comparing or combining the two.

## Assay methods

Microdialysis samples unbound drug in brain **extracellular fluid** (Kp,uu,BBB); homogenate methods
report **whole-brain** unbound concentration (Kp,uu,brain), including intracellular drug. For one
molecule the two can differ by over two orders of magnitude — imipramine is 0.015 by microdialysis
and about 3.5 by homogenate.

| `assay_method` | Source | Evidence from the paper |
|---|---|---|
| `microdialysis` | Gulave | *"Kp,uu,BBB values obtained exclusively through microdialysis"* |
| `brain_slice` | Chen | Vu,brain *"determined in vitro in brain slices"* |
| `homogenate` | Kosugi, Lawrenz, Giang | e.g. *"measured in CD-1 mouse brain homogenate"* |
| `mixed_or_unknown` | Morales | mixes all three, does not record which per compound |

The mapping is `SOURCE_ASSAY` in `src/merge_sources.py`. An unlisted source is labelled
`mixed_or_unknown` with a warning, so a new dataset needs no code change.

`assay_method` is a feature by default — [`features.add_conditions`](PREPDATA.md#add_conditions)
one-hot encodes it into the `conditions` block. Three of the four methods each come from a single
paper, so the encoding also carries which paper a row came from, confounded with its chemistry.
