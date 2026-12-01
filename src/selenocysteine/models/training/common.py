"""Data handling shared by every training backend.

Datasets are chosen with `--datasets NAME` or `--datasets NAME:TARGET,TARGET` and merged at run time into
one wide table with a head per source x target. The `challenge` data is always
loaded (it supplies the four scored heads and the pinned split) but is trained on only when listed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from selenocysteine.data_tools import reconstruction, standardization
from selenocysteine.data_tools.inputs import is_known_input
from selenocysteine.data_tools.merge_datasets import merge, scored_source, unlabelled_datasets
from selenocysteine.representations.foundation_alias import load_aliases, resolve_alias
from selenocysteine.data_tools.overlap import add_keys
from selenocysteine.data_tools.paths import DATA_DIR


def slug(specs: list[str]) -> str:
    """Directory-safe name for a list of dataset specs."""
    return "+".join(specs).replace(":", "-").replace(",", "_") or scored_source()


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags every backend shares."""
    parser.add_argument(
        "--datasets",
        nargs="+",
        action="append",
        default=None,
        metavar="NAME:TARGET,TARGET",
        help="One dataset config; repeat --datasets for several. Only the datasets you list are trained on: names are those of --list-datasets, so --datasets challenge pubchem:CYP1A2 trains on both and --datasets pubchem:CYP1A2 on the "
        "auxiliary data alone (the challenge heads are then scored with the same-target auxiliary head). Heads are "
        "named {target}-{source}, e.g. bindingdb:CYP2D6,CYP1A2 tdi. Every config is trained once per seed.",
    )
    parser.add_argument("--list-datasets", action="store_true", help="List selectable datasets and exit")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Where the source CSVs live (default: DATA_FOLDER, else data)")
    parser.add_argument(
        "--split-strategy",
        default="scaffold",
        choices=["scaffold", "butina", "random", "blind_histogram"],
        help="How to hold out val/test. 'scaffold' is the pinned default every recorded result "
        "uses; 'blind_histogram' instead makes the held-out slices match the blind set's similarity distribution "
        "(see data_tools.split_column), which is not comparable to it. How far it shifts a fine-tuned model "
        "has not been measured.",
    )
    parser.add_argument("--split-seed", type=int, default=0, help="Seed for the merged table's split (default: 0)")
    standardization.add_argument(parser)
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=None,
        help="Heads to train on (default: every head of the selected datasets). Missing labels are masked in the loss.",
    )
    parser.add_argument(
        "--init",
        default=None,
        metavar="PATH",
        help="Weights to start from instead of the backend's own default: a path, or an alias from "
        "`se fm alias`. Takes a chemprop checkpoint (--model chemprop/chemeleon), an Atom-JEPA "
        "encoder.pt, or a finished Uni-Mol run directory, so a run can continue another one.",
    )
    parser.add_argument(
        "--unlabelled-datasets",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Label-free datasets whose molecules join the train split with every head null, e.g. `test` "
        "(the blinded split). They train nothing by themselves, so this needs --reconstruct-rep: the "
        "reconstruction heads are what they supply a target for. See --list-datasets.",
    )
    parser.add_argument(
        "--reconstruct-rep",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Registered representation(s) to predict as extra regression heads, instead of feeding in as "
        "features. Columns are filtered to the finite non-constant ones, ranked by variance, cut to "
        "--reconstruct-dims and z-scored. Computable without a label, so unlabelled molecules train them.",
    )
    parser.add_argument(
        "--reconstruct-dims",
        type=int,
        default=48,
        help="How many columns per reconstruction representation to keep, highest variance first "
        "(default: 48; 0 keeps every usable column)",
    )
    parser.add_argument(
        "--reconstruct-weight",
        type=float,
        default=0.2,
        help="Task weight on each reconstruction head; label heads stay at 1.0 (default: 0.2)",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for outputs (default: the run's own folder under results/runs/; with several runs and an explicit path, <output-dir>/<config>/seed<N>)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed, or the first seed with --n-seeds (default: 42)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Train every config once per seed listed")
    parser.add_argument("--n-seeds", type=int, default=None, help="Train every config with seeds --seed .. --seed+N-1")


def merge_stage(specs: dict[str, list[str] | None], args: argparse.Namespace):
    """Merge the challenge with the given sources on the pinned split.

    Returns (table, heads, scored, tasks) exactly as data_tools.merge_datasets.merge,
    with the SMILES column standardized: the graph backends read SMILES straight
    off this table, so this is where their featurization input is normalized, as
    `featurize` is for the cached representations.

    The split and the identity keys are computed inside `merge` on the SMILES as
    written. That is deliberate: the InChIKey blocks those keys use are already
    invariant to the salt form, charge state and spelling that standardization
    changes, so normalizing first would move no molecule between splits.
    """
    table, heads, scored, tasks = merge(
        # The scored dataset's source is always loaded for the pinned split and scoring; its labels train
        # only if listed.
        {scored_source(): None, **specs},
        data_dir=args.data_dir,
        split_strategy=args.split_strategy,
        split_seed=args.split_seed,
        unlabelled=getattr(args, "unlabelled_datasets", None),
    )
    mode = getattr(args, "standardization", None)
    raw = table["SMILES"].to_list()
    table = standardization.standardize_column(table, "SMILES", mode)
    rewritten = standardization.changed(raw, table["SMILES"].to_list())
    if rewritten:
        print(
            f"  standardization={standardization.resolve(mode)}: {rewritten}/{len(raw)} SMILES rewritten",
            file=sys.stderr,
        )
    reps = getattr(args, "reconstruct_rep", None)
    if reps:
        # After standardization: the cache is keyed on the SMILES string, so the targets are computed
        # from exactly the SMILES the backend will featurize.
        table, rebuilt = reconstruction.add_heads(table, reps, getattr(args, "reconstruct_dims", 48))
        heads = [*heads, *rebuilt]
        tasks = {**tasks, **{head: "regression" for head in rebuilt}}
    return table, heads, scored, tasks


def resolve_init(args: argparse.Namespace, parser: argparse.ArgumentParser, directory: bool = False) -> str | None:
    """The weights `--init` names, with aliases resolved and existence checked; None when unset.

    `directory` is for a backend that resumes from a run folder (Uni-Mol) rather than a single file.
    """
    value = getattr(args, "init", None)
    if value is None:
        return None
    path = Path(resolve_alias(value)).expanduser()
    if not path.exists():
        known = sorted(load_aliases())
        parser.error(
            f"--init {value!r} is neither an existing path nor a known alias"
            + (f" ({', '.join(known)})" if known else " (no aliases are recorded yet; see `se fm alias`)")
        )
    if directory and not path.is_dir():
        parser.error(f"--init {path} must be a run directory for this backend, not a file")
    if not directory and not path.is_file():
        parser.error(f"--init {path} must be a weights file for this backend, not a directory")
    return str(path)


def reconstruction_heads(heads: list[str], args: argparse.Namespace) -> list[str]:
    """The reconstruction heads among `heads`, in order: what --reconstruct-weight applies to."""
    reps = getattr(args, "reconstruct_rep", None) or []
    wanted = {head for name in reps for head in reconstruction.head_names(name, len(heads))}
    return [head for head in heads if head in wanted]


def validate_reconstruction(args: argparse.Namespace, parser: argparse.ArgumentParser, supported: bool) -> None:
    """Shared checks for --reconstruct-rep / --unlabelled-datasets."""
    reps = getattr(args, "reconstruct_rep", None)
    unlabelled = getattr(args, "unlabelled_datasets", None)
    if (reps or unlabelled) and not supported:
        parser.error(
            "--reconstruct-rep/--unlabelled-datasets need per-head task weights, which only the "
            "chemprop-based backends (--model chemprop, --model chemeleon) support"
        )
    if unlabelled and not reps:
        parser.error(
            "--unlabelled-datasets needs --reconstruct-rep: without a head every molecule can supply a "
            f"target for, label-free molecules are dropped. Label-free datasets: {unlabelled_datasets()}"
        )
    unknown = [name for name in reps or [] if not is_known_input(name)]
    if unknown:
        parser.error(f"unknown --reconstruct-rep name(s): {unknown}")
    if getattr(args, "reconstruct_dims", 0) < 0:
        parser.error("--reconstruct-dims cannot be negative (0 keeps every usable column)")


def prepare_joint_split(
    specs: dict[str, list[str] | None], args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    """Train/val frames plus (target columns, {scored head: head whose prediction scores it}) for Python-API backends.

    Train holds every pinned-train molecule with at least one selected label, so
    auxiliary-only molecules still train their head. Val is the pinned val split.
    """
    table, heads, scored, tasks = merge_stage(specs, args)
    if not args.use_challenge:
        target_columns = args.target_columns or [h for h in heads if h not in scored]
        if any(h in scored for h in target_columns):
            parser.error("--target-columns lists challenge heads but the config does not include challenge")
        if not target_columns:
            parser.error("nothing to train on: list challenge or an auxiliary dataset in --datasets")
    else:
        target_columns = args.target_columns or heads
    unknown = [c for c in target_columns if c not in heads]
    if unknown:
        parser.error(f"--target-columns not among heads {heads}: {unknown}")
    if not args.use_challenge:
        # Score each ADMET head with the first auxiliary head of the same target (CYP1A2-Direct <- CYP1A2-PubChem).
        eval_map = {}
        for head in scored:
            prefix = head.split("-")[0] + "-"
            matches = [c for c in target_columns if c.startswith(prefix)]
            # percent-inhibition heads are on a different scale from pIC50; prefer any potency head
            match = next((c for c in matches if "pctinhib" not in c), matches[0] if matches else None)
            if match is not None:
                eval_map[head] = match
                print(f"  scoring {head} with {match}", file=sys.stderr)
    else:
        eval_map = {h: h for h in target_columns if h in scored}
    if not eval_map:
        parser.error(f"nothing to score: need a scored head ({scored}) or an auxiliary head of the same target")
    if any(tasks[h] == "classification" for h in target_columns):
        print("  binary heads present: training as regression, 0/1 labels as numbers", file=sys.stderr)

    df = pd.DataFrame(add_keys(table).to_dict(as_series=False))  # avoids the pyarrow dependency of .to_pandas()
    has_label = df[target_columns].notna().any(axis=1) & df["SMILES"].notna()
    train_df = df.loc[(df["split"] == "train") & has_label].copy()
    val_df = df.loc[df["split"] == "val"].copy()

    if train_df.empty:
        raise ValueError("No training examples")
    if not val_df[list(eval_map)].notna().any().any():
        raise ValueError(f"No validation examples for {list(eval_map)}")

    # Guard against structural leakage between train and validation.
    overlap = set(train_df["inchikey_block"]) & set(val_df["inchikey_block"])
    if overlap:
        raise ValueError(f"Train/validation overlap: {len(overlap)} connectivity blocks")
    return train_df, val_df, target_columns, eval_map


def write_val_outputs(
    output_dir: Path,
    run_id: str,
    val_df: pd.DataFrame,
    train_df: pd.DataFrame,
    pred_by_head: dict[str, np.ndarray],
    eval_map: dict[str, str],
    run_info: dict[str, object],
) -> None:
    """Score each scored head on val; write predictions.csv (long format) and metrics.csv."""
    long_frames, metric_rows = [], []
    for head, source in eval_map.items():
        labelled = val_df[head].notna().to_numpy()
        actual = val_df.loc[labelled, head].to_numpy(dtype=float)
        pred = pred_by_head[source][labelled]
        rmse = float(np.sqrt(mean_squared_error(actual, pred)))
        model_id = f"{run_id}_{head}"
        long_frames.append(pd.DataFrame({
            "model_id": model_id,
            "inchikey_block": val_df.loc[labelled, "inchikey_block"].to_numpy(),
            "fold": "val",
            "target": head,
            "pred": pred,
        }))
        metric_rows.append({
            "model_id": model_id,
            "target": head,
            "pred_head": source,
            **run_info,
            "n_train": int(train_df[source].notna().sum()),
            "n_val": int(labelled.sum()),
            "val_rmse": rmse,
        })
        print(f"Validation RMSE {head}: {rmse:.4f}")

    prediction_path = output_dir / "predictions.csv"
    pd.concat(long_frames).to_csv(prediction_path, index=False)
    metrics_path = output_dir / "metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    print(f"Macro validation RMSE: {np.mean([r['val_rmse'] for r in metric_rows]):.4f}")
    print(f"Predictions saved to: {prediction_path}")
    print(f"Metrics saved to: {metrics_path}")

