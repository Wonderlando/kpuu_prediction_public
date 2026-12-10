"""
Runs the full pipeline: loads and prepares the data, cross-validates a model (5-fold, keeping each
Bemis-Murcko scaffold in one fold unless --split random), refits it on every row, and saves plots,
metrics and run details to reports/<run name>/ and the refit model to models/<run name>.joblib.

--dataset picks the data: public (default) reads data/merged_sources.csv, internal downloads the internal
data from Dropbox (needs the DROPBOX_* credentials, see src/load_internal.py), and combined stacks the two on the
features they share (src/combine_datasets.py), so it needs Dropbox too.

The public data is read from data/merged_sources.csv as it is; --rebuild-data re-runs the merge first.

Examples:
    python main.py --build-data          # rebuild data/merged_sources.csv from data/partitioned/
    python main.py
    python main.py --rebuild-data        # rebuild data/merged_sources.csv, then train on it
    python main.py --dataset internal --model ridge
    python main.py --dataset combined --model ridge  # public and internal stacked on their shared features
    python main.py --blocks physchem maccs # model on two feature blocks only
    python main.py --keep-high-kpuu        # keep the rows the default drops
    python main.py --keep-all-mw           # model every molecular weight, not just the drug-like range
    python main.py --model lasso --blocks physchem pka conditions --terms squared assay_interactions
    python main.py --model bagged_linear --param n_estimators=200 --param max_samples=0.8
    python main.py --model gaussian_process --pca 10  # 10 principal components, not every descriptor
    python main.py --split random --folds 10 --run-name random10
"""
import argparse
import ast
import subprocess
import sys
import time
from datetime import datetime

import joblib
import matplotlib
matplotlib.use('Agg')  # write figures to files without opening windows

from src.columns import DEFAULT_BLOCKS, FEATURE_BLOCKS
from src.evaluate import cross_validate_model, generate_report, group_fit_params
from src.models import MODELS, with_pca
from src.features import EXPANSIONS, FEATURE_SETS
from src.prep_data import (DATASETS, KPUU_CAP, MERGED_DATA, MW_RANGE, N_FOLDS, PARTITIONED_DATA, ROOT,
                           SPLITS, load_data, prepare_data, rebuild_merged_data)

def parse_param(text: str):
    """
    Parses KEY=VALUE into (key, value), reading the value as a Python literal when possible
    (so 200 is an int, 0.8 a float, None None) and as a string otherwise.
    """
    key, sep, value = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError(f'expected KEY=VALUE, got {text!r}')
    try:
        value = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    return key, value

def parse_components(text: str):
    """
    Reads --pca: a whole number of components, or a decimal share of the variance to keep.
    """
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected a whole number or a decimal, got {text!r}')

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=DATASETS, default='public',
                        help='public: the merged CSV given by --data; internal: the internal data from Dropbox; '
                             'combined: both, stacked on the features they share. Default: %(default)s')
    parser.add_argument('--data',
                        help=f'public dataset path, relative to the repo root (default: {MERGED_DATA}); '
                             'for --dataset public and the public half of --dataset combined')
    parser.add_argument('--build-data', action='store_true',
                        help=f'rebuild {MERGED_DATA} (public data only) from {PARTITIONED_DATA} and exit, '
                             'without training')
    parser.add_argument('--rebuild-data', action='store_true',
                        help=f'rebuild {MERGED_DATA} from {PARTITIONED_DATA} first, then train on it as usual '
                             '(public data only; by default the existing file is read as it is)')
    parser.add_argument('--blocks', nargs='+', choices=list(FEATURE_BLOCKS), default=list(DEFAULT_BLOCKS),
                        metavar='BLOCK', help=f'feature blocks to model on, from: {", ".join(FEATURE_BLOCKS)} '
                                              f'(default: {" ".join(DEFAULT_BLOCKS)})')
    parser.add_argument('--keep-high-kpuu', action='store_true',
                        help=f'keep the rows whose Kp,uu is {KPUU_CAP:g} or more; by default they are dropped, '
                             'as the team models without them')
    parser.add_argument('--keep-all-mw', action='store_true',
                        help=f'keep the rows outside the {MW_RANGE[0]:g}-{MW_RANGE[1]:g} molecular weight range; '
                             'by default only that drug-like range is modelled')
    parser.add_argument('--features', choices=sorted(FEATURE_SETS), default=None, metavar='SET',
                        help='cut the chosen blocks down to a named handful of descriptors '
                             f'({", ".join(sorted(FEATURE_SETS))}); default: every feature in the blocks')
    parser.add_argument('--terms', nargs='+', choices=list(EXPANSIONS), default=[], metavar='TERM',
                        help=f'extra terms built from the continuous features, from: {", ".join(EXPANSIONS)} '
                             '(default: none). squared adds x**2; assay_interactions gives each descriptor '
                             'its own slope per assay method')
    parser.add_argument('--model', choices=sorted(MODELS), default='bagged_linear', help='default: %(default)s')
    parser.add_argument('--param', type=parse_param, action='append', default=[], metavar='KEY=VALUE',
                        help='model hyperparameter; repeat for several (e.g. --param n_estimators=200)')
    parser.add_argument('--pca', type=parse_components, metavar='N',
                        help='reduce the features to N principal components before the model (a whole number), '
                             'or to the components holding a share of the variance (a decimal, e.g. 0.95). '
                             'Fitted per fold inside the pipeline. Default: no reduction')
    parser.add_argument('--split', choices=SPLITS, default='scaffold',
                        help='scaffold: keep each Bemis-Murcko scaffold in one fold; random: plain shuffled K-fold, '
                             'whose scores are optimistic (default: %(default)s)')
    parser.add_argument('--folds', type=int, default=N_FOLDS,
                        help='number of cross-validation folds (default: %(default)s)')
    parser.add_argument('--run-name', help='output folder name (default: <timestamp>_<dataset>_<model>)')
    # Combinations that cannot work (--data or --rebuild-data with the internal data) are refused by load_data,
    # a scaffold split of rows without a scaffold by prepare_data
    return parser.parse_args(argv)

def git_commit():
    """
    Current commit hash, marked -dirty if there are uncommitted changes; None outside a git repo.
    """
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True)
        return commit + ('-dirty' if dirty.strip() else '')
    except (OSError, subprocess.CalledProcessError):
        return None

def main(argv=None):
    args = parse_args(argv)
    start = time.time()

    if args.build_data:
        merged = rebuild_merged_data()
        print(f'{merged.shape[0]} rows x {merged.shape[1]} columns '
              f'({merged["SMILES"].nunique()} distinct molecules) -> {MERGED_DATA}')
        return
    params = dict(args.param)
    run_name = args.run_name or f'{datetime.now():%Y%m%d_%H%M%S}_{args.dataset}_{args.model}'
    report_dir = ROOT / 'reports' / run_name
    model_path = ROOT / 'models' / f'{run_name}.joblib'
    # Never overwrite an earlier run
    if report_dir.exists() or model_path.exists():
        sys.exit(f'Run {run_name!r} already exists; pick another --run-name')

    # Load the data; an argument combination load_data refuses stops the run here, before anything is written
    data = load_data(args.data, dataset=args.dataset, rebuild=args.rebuild_data)

    # Prepare the data: clean it, build the features (the chosen blocks, the scaffolds), then split it into
    # X / y and cross-validation folds
    # fingerprints come from the cleaned data, before block selection, so the Tanimoto applicability
    # domain does not depend on which blocks this run models
    X, y, groups, folds, fingerprints, scaffolds = prepare_data(data, args.dataset, args.blocks, args.split,
                                                     args.folds, args.terms,
                                                     cap_kpuu=not args.keep_high_kpuu,
                                                     mw_range=None if args.keep_all_mw else MW_RANGE,
                                                     features=args.features)
    # Rows are measurements, not molecules: clean_data averages the rows that repeat a measurement, but a
    # molecule measured by several methods, or under different conditions, still has one row per measurement
    print(f'{run_name}: {args.model} on {args.dataset} data, {X.shape[0]} rows ({groups.nunique()} distinct '
          f'{groups.name}) x {X.shape[1]} features from {" ".join(args.blocks)}'
          f'{f" restricted to {args.features}" if args.features else ""}, '
          f'{len(folds)}-fold {args.split} CV')

    # Build the model, optionally reducing the features it sees first
    model = with_pca(MODELS[args.model](**params), args.pca)

    # Evaluate the model by cross-validation: a fresh copy is fit on each fold's training rows
    evaluation = cross_validate_model(model, X, y, folds, fingerprints, scaffolds)

    # Train the model to save on every row; the cross-validation scores estimate how it does on new molecules
    model.fit(X, y, **group_fit_params(model, scaffolds))

    # Generate the report; the title names the data so public and internal plots can't be mistaken for each other
    title = f'{args.model} on {args.dataset} data, {args.split} split'
    generate_report(evaluation, report_dir, title, model, X, groups, started=start, details={
        'run_name': run_name,
        'command': ' '.join(sys.argv),
        'git_commit': git_commit(),
        # A path to record, and a merge to rebuild, only where the run reads the public file - on its own or as
        # the public half of a combined run; the internal data's location is fixed in src/load_internal.py
        'data': {'dataset': args.dataset,
                 **({'path': args.data or MERGED_DATA, 'rebuilt': args.rebuild_data}
                    if args.dataset != 'internal' else {}),
                 'blocks': args.blocks, 'feature_set': args.features, 'terms': args.terms,
                 'kpuu_cap': None if args.keep_high_kpuu else KPUU_CAP,
                 'mw_range': None if args.keep_all_mw else list(MW_RANGE)},
        'split': {'scheme': args.split, 'n_folds': args.folds, 'random_state': 0},
        'model': {'name': args.model, 'params_given': params, 'pca': args.pca,
                  'saved_to': str(model_path.relative_to(ROOT))},
    })

    # Save the model, last so a failed report leaves no orphan model
    joblib.dump(model, model_path)

    print(evaluation.metrics.round(3).to_string())
    print(f'Saved report to {report_dir.relative_to(ROOT)}/ and model to {model_path.relative_to(ROOT)}')

if __name__ == '__main__':
    main()
