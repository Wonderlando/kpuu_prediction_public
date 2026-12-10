# Preparing the data

> **Keep this file in step with the code.** If you change `prep_data.prepare_data`, `src/features.py`
> or the feature blocks in `src/columns.py`, update it in the same pull request.
> [PIPELINE.md](PIPELINE.md) is the overview; [LOADDATA.md](LOADDATA.md) covers everything up to this
> point, and [EVALUATION.md](EVALUATION.md) picks up after it.

`prepare_data` is every step between loading and modelling, and the same steps serve every dataset:

```
clean_data  →  build_features  →  split_columns  +  cv_folds
     └─────→  the fingerprint block, set aside for the Tanimoto domain
```

It returns five things: `X`, `y`, `groups`, `folds` and `fingerprints` — see
[The fingerprints it sets aside](#the-fingerprints-it-sets-aside).

## Cleaning

Whatever `load_data` returned goes through the same `clean_data`:

| Step in `clean_data` | Public data | Internal data |
|---|---|---|
| Strip spaces from headers, rename with `RENAME` | already named `Drug name` / `Kpuu observed` / `pKa_Acidic` / `pKa_Basic` | `Drug_ID` / `Kpuu_observed` / `pKa (most acid)` / `pKa (most basic)` renamed |
| Keep rows with a positive numeric Kp,uu, warning about the rest | rows whose Kp,uu is 0, missing or text are dropped; no small value is invented | same |
| Drop rows with Kp,uu >= `KPUU_CAP` (3), unless `cap_kpuu=False` / `--keep-high-kpuu` | 43 of 582 rows | same rule; `clean_data` warns how many it dropped |
| Drop `SOURCES_COL`, the merge's record of the source paper(s) | `sources` | none |
| Average repeated measurements (`average_replicates`) | 95 of the 539 capped rows become 39 | same rule; `clean_data` warns how many it averaged |
| Drop constant columns (`NON_FEATURES` such as `Scaffold_ID` are exempt) | | |

### `normalize_columns`

`normalize_columns` (in `src/columns.py`) is what gives every dataset the same names, and almost all
of its work is on the internal side — on `merged_sources.csv` it changes none of the 14,661 columns.
It reconciles four kinds of difference:

| Kind | Example | Handled by |
|---|---|---|
| whole column names | `Drug_ID` → `Drug name`, `pKa (most acid)` → `pKa_Acidic` | `RENAME` |
| a different block prefix for the same descriptors | `RDKit_MolWt` → `physchem_MolWt` | `PREFIX_ALIASES` |
| capitalization | `ECFP4_7` → `ecfp4_7` | the block prefix, matched ignoring case |
| names with nothing in common | `RadiusOfGyration` → `rog_0` | `NAME_ALIASES` |


### The Kp,uu cap

`clean_data` drops rows whose Kp,uu is `KPUU_CAP` (3) or more. Kp,uu above 1 already means more
unbound drug in brain than in plasma, and the team models without the extreme tail; `--keep-high-kpuu`
(or `cap_kpuu=False`) keeps it, and `run_details.json` records which was used under `data.kpuu_cap`.

The cap runs **before** the constant-column check, because removing rows can leave a column with a
single value, and such a column has to go for the same reason any constant one does.

### Repeated measurements

`average_replicates` collapses rows that repeat a measurement — rows holding the same value in
**every** column but `Kpuu observed` and `Drug name` — into a single row whose Kp,uu is the
**geometric mean** of theirs. On the public data that is 95 of the 539 capped rows becoming 39, so a
default run models 483 rows rather than 539; the 326 distinct structures are untouched, since every
group averaged shares one structure.

Four details decide what merges:

- **The key is the data, not a list of columns.** Everything the frame still carries but the target
  and the row's name is compared, so the structure, the assay method and whichever conditions are
  present all have to agree — in a combined run that is the shared columns only, the internal-only
  conditions having been dropped before `clean_data` (see
  [The combined dataset](LOADDATA.md#the-combined-dataset)). Rows measured by different methods are
  never averaged — microdialysis and homogenate report different physical quantities (see
  [Assay methods](LOADDATA.md#assay-methods)) — and no column is named in the code, so a new
  dataset's conditions join the key on their own.
- **The name is left out of the key, the source column has already gone.** Papers spell one molecule
  several ways (`Olanzapine` in one source, an internal-style identifier in another), and `sources`
  is dropped just above, so a measurement two papers report identically is recognised as one.
- **Numbers are compared at float32.** Two sources can write one value to different precision — the
  pKa workbook's sheets hold `6.50668404160254` against `6.506684041602538` for the same molecule —
  and matching at full float64 would let the last bit of a CSV decide whether two rows merge. That
  round-off alone kept 8 rows apart (Loxapine, Atomoxetine, Trazodone, Temazepam). No descriptor
  here is meaningful to 7 significant digits, so the tolerance cannot merge values that really differ.
- **The mean is geometric**, i.e. the arithmetic mean of `log10(Kp,uu)`, which is what
  `split_columns` hands the model. Kp,uu is strongly right-skewed, and an arithmetic mean of two
  replicates that disagree ten-fold would sit near the larger one.

The averaging runs **after** the cap: a measurement at or above `KPUU_CAP` is dropped, not blended
into its replicate, so `--keep-high-kpuu` changes which rows exist before any of them is averaged.
Like the cap, it runs **before** the constant-column check, since losing rows can leave a column
constant.

What it does **not** do is make each molecule unique: rows measured by different methods still
disagree, and that spread is real — it sets a floor on achievable error.

**It merges whatever the data cannot tell apart, which is not always one compound.** Two cases on
the public data are worth knowing before reading a prediction for them:

- Enantiomer pairs recorded under one structure — `citalopram` / `escitalopram` (1.43 and 0.78),
  `bupivacaine` / `levobupivacaine`, `levofloxacin` / `ofloxacin` — merge, because the SMILES, and
  therefore every feature, is identical for both. Any real stereochemical difference is averaged away;
  no model built on these features could have used it.
- The two structures that are wrong at source (`CLAUDE.md`, *Known problems*) would merge with the
  compound whose structure they carry — `Mesoridazine` with `Methotrexate` (0.1 and 0.0061, a 16-fold
  disagreement) and `Selegiline` with `Sertraline` — because averaging turns two conflicting labels
  into one wrong one. `merge_sources.repair_mislabelled` gives those rows their own structures before
  the merge, so neither pair reaches the averaging. The guard is upstream, where it belongs: a newly
  mislabelled row would merge the same way until it is added to `MISLABELLED`.

The widest disagreements inside a merged group are a useful sanity check:
Loperamide (13-fold), Rizatriptan (10-fold) and Dantrolene (8-fold), all within one assay method.

### Not done, on purpose

- **No measurement is excluded beyond an unusable Kp,uu.** Excluding outliers or particular
  conditions is a modelling choice, and this stage does not make it for you.
- **Every column that is not an identifier, the target or in a feature block becomes a condition
  feature.** So a new column in a future file (a batch number, fu, total Kp) becomes a feature too,
  whatever it is called; one derived from the target would leak it. `add_conditions` warns with the
  list on every run: check it whenever a new version of the file arrives, and run without the
  `conditions` block (`--blocks` without it) if it holds something it should not.
- **The internal data's measurement conditions other than the assay method are dropped when it is
  combined with the public data**, which has no counterpart for them. See
  [LOADDATA.md](LOADDATA.md#the-combined-dataset).

## Building the features

`build_features` runs after `clean_data` and before the split, in this order: `add_derived`,
`add_ionization`, `add_conditions`, `select_blocks`, `select_named`, `add_expansions`,
`add_scaffolds`.
`add_derived` goes first because it reads the raw pKa, which `add_ionization` then replaces.

### `add_derived`

Four quantities a medicinal chemist would reason about, computed row-wise from descriptors the data
already carries, making up the `derived` block:

| column | is |
|---|---|
| `derived_logd` | log D at blood pH — the lipophilicity of the species actually present, where `physchem_MolLogP` describes the neutral molecule |
| `derived_cns_mpo` | Wager's CNS MPO desirability score (0–6), the standard CNS-likeness composite |
| `derived_lysosomal_trapping` | log10 of how far a weak base concentrates in an acidic compartment (pH 5) relative to plasma |
| `derived_tpsa_per_mw` | polar surface area per dalton: polarity independent of size |

**None of these is new information.** Each is a function of columns already present, so a model free
to fit arbitrary shapes can in principle recover them. Measured over ten scaffold-CV fold seeds they
are worth about **−0.001** weighted RMSE — real in direction (eight wins, two ties, no losses) but far
below the ~0.01 spread between fold seeds. They are kept to be read rather than for the score:
`derived_cns_mpo` and `derived_logd` are what a project team triages on.

The trapping term is the pH-partition hypothesis — a base that is neutral in plasma turns ionized,
and so is held, in an acidic compartment. It should raise whole-brain (homogenate) Kp,uu without
raising the extracellular (microdialysis) one, so it is expected to act per assay method; see
[`add_expansions`](#add_expansions).

A dataset missing any of the descriptors they are built from gets an empty block and a warning,
not an error.

### `add_ionization`

Replaces the two pKa columns with the fraction of each site ionized at blood pH (7.4) by
Henderson-Hasselbalch: `pKa_Acidic_ionized_pH7.4` (the acidic site deprotonated) and
`pKa_Basic_ionized_pH7.4` (the basic site protonated). These two make up the `pka` block.

A pKa of +inf (acid) or -inf (base) means the molecule has no such site and gives 0. NaN means unknown
and stays NaN, for the model pipeline to impute. The raw pKa never reach the model.

### `add_conditions`

Turns the measurement conditions into features of the `conditions` block. 

A text column becomes one 0/1 column per value (`condition_<column>_<value>`); a numeric one is kept
as it is (`condition_<column>`), so a numeric code is read as a number. On the public data the rule
catches exactly one column, `assay_method` — `sources` matches it too but `clean_data` has already
dropped it — and turns it into four indicators:

| column | rows (default run) |
|---|---|
| `condition_assay_method_brain_slice` | 41 |
| `condition_assay_method_homogenate` | 259 |
| `condition_assay_method_microdialysis` | 94 |
| `condition_assay_method_mixed_or_unknown` | 145 |

On the internal data the same rule picks up that file's experimental conditions without any pipeline
code naming them. **Every run warns which columns these were.** Check it whenever a
new version of a file arrives. The values to encode are taken from all rows, which reveals no target —
at worst a fold's training rows lack a value its test rows have, and its column is all 0 there.

What the methods mean, and why the encoding also carries which paper a row came from, is in
[LOADDATA.md](LOADDATA.md#assay-methods).

### Feature blocks (`select_blocks`)

`FEATURE_BLOCKS` in `src/columns.py` names each block by the prefixes of its columns, matched
ignoring case. By the time `select_blocks` runs, `clean_data` has already reconciled the two datasets'
spellings through [`normalize_columns`](#normalize_columns), so one name means one feature.
`FEATURE_BLOCKS` still lists `rdkit_` so that code classifying a column *before* cleaning finds its
block.

A run keeps `DEFAULT_BLOCKS` unless given `--blocks`; pass every name to keep everything.

| Block | What it is | Public columns | In the default |
|---|---|---|---|
| `physchem` | RDKit molecular descriptors — weight, logP, TPSA, counts | 192 | **yes** |
| `pka` | the two fractions ionized at pH 7.4, from `add_ionization` | 2 | **yes** |
| `derived` | the four quantities from `add_derived` | 4 | **yes** |
| `conditions` | how the value was measured, from `add_conditions` | 4 | **yes** |
| `ecfp4` | Morgan fingerprint, radius 2 | 1,711 | no |
| `ecfp6` | Morgan fingerprint, radius 3 | 1,990 | no |
| `fcfp4` | Morgan fingerprint, radius 2, feature-based | 1,256 | no |
| `rdkitfp` | RDKit path fingerprint | 2,048 | no |
| `atompair` | atom-pair fingerprint | 1,670 | no |
| `torsion` | topological-torsion fingerprint | 967 | no |
| `maccs` | MACCS structural keys | 144 | no |
| `holistic` | 3D shape and autocorrelation descriptors (GETAWAY, MORSE, RDF, WHIM, PBF…) | 1,104 | no |
| `logd` | predicted logD | 1 | no |
| `pubchem` | PubChem substructure keys | 0 | no |
| `xtb` | semi-empirical quantum descriptors | 0 | no |

Counts are the public data after `clean_data`, which is why they fall short of the 2,048 a
fingerprint is generated with: a bit no molecule sets is constant and dropped. `pubchem` and `xtb` are
empty in the merged file altogether, so asking for them warns and the run goes on without them. A
default run is 201 columns on the public data.

`holistic` is out of the default because it needs a 3D conformer, so no dataset but the public one has
it, and dropping it scored better on every model tried (ridge +0.106 R², random forest +0.017) and
brought the Williams h\* back into range. The fingerprint blocks are out too, so a default run models
the descriptors rather than substructure bits. Both are results measured on this data, not fixed facts
— worth re-checking rather than inheriting.

Note that the default does **not** make every column continuous: `add_conditions` produces 0/1
indicators, and parts of `physchem` are counts that happen to be 0/1 on a given dataset.
`features.continuous_features` is what decides that, per dataset rather than per block.

`select_blocks` runs after `clean_data`, so blocks that are empty or constant in a dataset have
already gone:

- an unknown block name raises;
- a requested block with no columns in the data (e.g. pubchem and xtb in the public data) gives a
  warning, and the run goes on with the blocks that are there;
- no column is left outside the blocks: `add_conditions` has already made every such column part of
  the conditions block, so a new molecular block (a new fingerprint, say) counts as conditions until
  its prefix is added to `FEATURE_BLOCKS`;
- a text column in a chosen block raises, since it would crash the model's scaler.

Every feature column of the public data belongs to a block, so `--blocks` with every name
reproduces a run on all features exactly.

### Named feature sets (`select_named`)

`--blocks` chooses categories of feature; `--features` chooses particular columns out of whatever
those blocks produced. It cuts the frame down to a named handful of descriptors and keeps every
identifier column, so the split still works.

The sets live in `FEATURE_SETS` in `src/features.py`:

| set | columns | from |
|---|---|---|
| `minimal` | `physchem_TPSA`, `physchem_MolWt`, `physchem_NumHDonors` | polarity, size and hydrogen bonding |

`--features` offers the keys of that dict, so registering a new set is the whole job of adding one.
Called from Python, `select_named` also takes an explicit list of column names, which is how an
ad-hoc analysis tries a selection without registering it.

Two things about it are worth knowing:

- **names are matched canonically**, so one set works on both datasets. The public merge spells it
  `physchem_TPSA` and the internal file spells it `RDKit_TPSA`; matching the raw string would keep
  three columns on one dataset and none on the other, silently;
- **a name no dataset provides raises.** Modelling on two descriptors when three were asked for is
  worse than failing.

It runs *after* `select_blocks` and *before* `add_expansions`, which has two consequences: a derived
column such as `derived_cns_mpo` can be named, because `add_derived` has already run; and `--terms`
builds its extra terms on the surviving handful only, not on every column the blocks gave.

The run records which set was used — `"feature_set"` in `run_details.json`, `null` when the flag was
not given — and the console line reads `... x 3 features from physchem pka derived conditions
restricted to minimal`.

#### `--features minimal` needs an alpha to match

`ridge` defaults to `alpha=1000`, chosen for thousands of fingerprint columns against a few hundred
rows. On three features that over-regularizes badly, so the flag on its own does **not** reproduce
the result the set was chosen against. The minimal model it came from uses `alpha=10`:

| run (5-fold scaffold CV, one seed) | features | rmse |
|---|---|---|
| `--model ridge` | 201 | 0.561 |
| `--model ridge --features minimal` | 3 | 0.611 |
| `--model ridge --features minimal --param alpha=10` | 3 | 0.567 |

(Public data only. The same pattern holds on the internal data, but its figures are confidential
and deliberately not recorded here.)

At the default alpha the restriction costs 0.050 and misses the 0.025 budget the set was chosen
against; at `alpha=10` it costs 0.006 and holds it. **Pass
`--param alpha=10` when checking the minimal set against the full one.** A feature set does not carry
a suggested alpha, so the two can drift apart — worth fixing if more sets are added.

### `add_expansions`

Adds the extra terms named by `--terms`, to the continuous features only (squaring a 0/1 bit returns
the bit, and interacting two indicators just makes a rarer indicator). `--terms` with nothing returns
the data unchanged.

| term | adds | why |
|---|---|---|
| `squared` | `<column>_sq` = x² | curvature a linear model cannot otherwise fit |
| `assay_interactions` | `<column>_x_<method>` = x × each assay indicator | gives each descriptor its own slope per assay method, which the assay-method analysis found is needed: homogenate reads low for water-loving drugs and high for greasy ones |

The assay indicators sum to 1 on every row, so the first method alphabetically is held out as the
reference level and its slope is the plain column's; interacting with all of them would reproduce the
column itself and make the design singular.

### `add_scaffolds`

Gives every public molecule its Bemis-Murcko scaffold, computed from `SMILES` with RDKit exactly as
`features.add_scaffolds` does, as `Scaffold_ID` (a scaffold SMILES). An acyclic molecule has
an empty scaffold and keeps its own SMILES instead, so it is not pooled with every other chain; a
SMILES RDKit cannot parse stops the run.

The internal data has no SMILES and brings its own `Scaffold_ID` from `load_internal`, which
`add_scaffolds` leaves as it is. In a combined dataset both kinds of row sit in one column, so it
computes a scaffold for the rows that have a structure and leaves the rest with the label they came
with; a row with neither is left without one, and `cv_folds` refuses it rather than splitting it some
other way.

`Scaffold_ID` is in `NON_FEATURES`, like `SMILES`, so it never reaches `X`. It is a label to group
molecules by, and it is what the scaffold split groups on — see [Splitting](#splitting) below.

## The fingerprints it sets aside

`prepare_data` takes one thing out of the cleaned frame that never reaches `X`: the
`FINGERPRINT_BLOCK` (`ecfp4`) columns, returned as a fifth value. They are the structural
applicability domain — `evaluate.held_out_tanimoto`, described in
[EVALUATION.md](EVALUATION.md#applicability-domain-tanimoto-distance-srcevaluatepy).

It is taken **before** `build_features`, and that ordering is the point: `select_blocks` drops the
fingerprint blocks for any run that does not model them, which the default run does not, so taking it
afterwards would mean the domain changed whenever `--blocks` or `--features` did. A domain that
describes the chemistry must not depend on what a given run happens to model.

Whether it exists is read off the data, never off the dataset name. A dataset carrying no fingerprint
columns gets an empty frame (and a warning downstream) rather than invented ones. The internal data
has no `SMILES`, but it does carry a precomputed fingerprint block, so it gets a structural domain
too — keying this off `--dataset` would have silently thrown that away.

## Splitting

`split_columns` makes `X`, `y` (log10 Kp,uu) and `groups`; `cv_folds` makes the cross-validation
folds. Scaling is left to the model pipeline, so it is fit only on training data.

`prepare_data` returns those four, then **`fingerprints`**, and sixth **`scaffolds`** — the `Scaffold_ID` of every row, the
same column `cv_folds` groups a scaffold split on (`None` for a dataset that has none). It is there
for a model that cross-validates *inside* its own fit, such as `sparse_regression_cv`, so its inner
folds can hold out the same chemical series the outer ones do; `main.py` passes it to
`cross_validate_model`, which forwards it only to an estimator whose `fit` asks for `groups`.

### `cv_folds` and `split_columns` are two readings of one frame

`prepare_data` calls both on what `build_features` returns, and neither calls the other. `cv_folds`
gives back **row positions**, and those index the `X` and `y` that `split_columns` makes only because
all three come from that one frame in the same order — `split_columns` relabels the index but never
reorders or filters. That is why `cross_validate_model` selects with `.iloc` and not `.loc`: after
`split_columns` the index is `Drug name`, which is not unique, so a label-based selection would
multiply rows rather than choose them. They are separate calls because `cv_folds` needs
`Scaffold_ID`, which `split_columns` keeps out of `X`.

### `groups` is not what the folds are grouped by

Despite the name, the `groups` that `split_columns` returns is **not** handed to a `GroupKFold`. It
identifies the molecule a row measures — `SMILES` for the public data, the file's own ID for the
internal data, which has no structures, and the `molecule_id` column for the combined dataset
(`UNIQUE_ID` in `src/prep_data.py` picks it). It is used only to count distinct molecules, in the run
header and in `data.unique_molecules`. For the internal data every row is its own molecule, so that
counts rows.

**The folds are grouped on `Scaffold_ID` instead.** Every molecule sits in exactly one scaffold, so
holding out a scaffold holds out every repeat of its molecules *and* their close analogues. Grouping
on `groups` would hold out the repeats but let analogues sit on both sides of a fold, which flatters
the scores.

### Choosing a split

| `--split` | Folds | Use it for |
|---|---|---|
| `scaffold` (default) | `GroupKFold(shuffle=True, random_state=0)` on `Scaffold_ID` | holding out whole chemical series — and every repeat of a molecule — together |
| `random` | `KFold(shuffle=True, random_state=0)` | comparison, or data without scaffolds; repeats and close analogues sit on both sides of a fold, which flatters the scores (304 of 539 test rows share a structure with training) |

- A scaffold split refuses data where any row has no `Scaffold_ID` (an internal molecule the
  scaffold file does not list, say) and says to use `--split random`.
- In a combined dataset the two halves are grouped by different kinds of label, and not equally
  tightly; see [LOADDATA.md](LOADDATA.md#the-combined-dataset).
- Folds get equal numbers of **scaffolds, not rows**, so a large chemical series makes its fold
  larger. `evaluation.n_test` in `run_details.json` records each fold's size.
- The public scaffolds are strings RDKit writes, and the folds depend on them, so `run_details.json`
  records the RDKit version.
- A scaffold split does not remove the dataset effect: chemotypes still cluster by source paper and
  assay method. Rows with a wrong structure (the Morales ones in `CLAUDE.md`) land in the wrong
  scaffold group.
