"""CLI for inspecting and filling the molecular-representation feature cache."""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from selenocysteine.data_tools import standardization
from selenocysteine.data_tools.inputs import _CACHE_STEMS, INPUT_REGISTRY, featurize, is_known_input, is_supervised_input
from selenocysteine.data_tools.datasets import challenge
from selenocysteine.data_tools.load import load_data, load_test, load_train, test_file, train_file
from selenocysteine.representations.embedding_metrics import evaluate_embedding, evaluate_shift, fingerprint_shift
from selenocysteine.representations.foundation_alias import load_aliases
from selenocysteine.representations.unimol import PRETRAINED_CACHE_STEM as UNIMOL_CACHE_STEM
from selenocysteine.data_tools.paths import DATA_DIR, FEATURE_DIR
from selenocysteine.models.run_log import clean_interrupt

console = Console()


def _molecules(data_dir: Path) -> pl.DataFrame:
    """Unique SMILES of the challenge train and blinded test sets: what `se run` featurizes.

    Standardized under the active mode, so the molecule count and the --check
    coverage column are counted in the same spelling the cache is keyed on.
    """
    frames = [load_train(data_dir / train_file()).select("SMILES"), load_test(data_dir / test_file()).select("SMILES")]
    molecules = standardization.standardize_column(pl.concat(frames), "SMILES")
    return molecules.unique(subset=["SMILES"], keep="first", maintain_order=True)


def _size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError


# Cache stems are "{kind}_{path slug}_{size}_{mtime}". The slug keeps only the path's last 80 characters, so
# runs whose paths differ earlier share it and only the size and mtime tell their caches apart.
_SPEC_KINDS = ("chemprop", UNIMOL_CACHE_STEM, "unimol", "atom_jepa_bio", "atom_jepa", "monroe", "chemberta")


def _aliases_by_stem(stems: list[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Map each cached stem to the foundation-path alias naming the weights it came from, where there is one.

    Matches the way `featurize` picks a stem: by the weights' size and mtime when they are here, and by the path
    alone only when they are gone and exactly one embedding was made from it.

    Also returns, per alias with no match, the stems made from its path whose size or mtime differ: an embedding
    of older weights, or of these same weights copied without their timestamps (scp without -p).
    """
    kinds = "|".join(re.escape(k) for k in _SPEC_KINDS)
    found: dict[str, str] = {}
    outdated: dict[str, list[str]] = {}
    for alias, path in load_aliases().items():
        resolved = Path(path).expanduser().resolve()
        slug = re.sub(r"[^A-Za-z0-9]+", "_", str(resolved)).strip("_")[-80:]
        pattern = re.compile(rf"(?:{kinds})_{re.escape(slug)}_(\d+_\d+)")
        candidates = [s for s in stems if (m := pattern.fullmatch(s))]
        weights = resolved / "weights.pt" if resolved.is_dir() else resolved  # a monroe spec names its checkpoint dir
        try:
            stat = weights.stat()
        except OSError:
            matches = candidates if len(candidates) == 1 else []
        else:
            matches = [s for s in candidates if s.endswith(f"_{stat.st_size}_{int(stat.st_mtime)}")]
            if not matches and candidates:
                outdated[alias] = candidates
        for stem in matches:
            found[stem] = alias
    return found, outdated


def _finetune_specs() -> dict[str, str]:
    """Map each discoverable fine-tune alias to the `--input` spec that featurizes with it."""
    from selenocysteine.models.foundation_model import CATALOG, discover  # local: foundation_model imports this module

    return {f.alias: f"{CATALOG[f.model].kind}[{f.alias}]" for f in discover() if f.alias and CATALOG[f.model].kind}


def _check(cache_dir: Path, smiles: set[str] | None, default_only: bool = False) -> None:
    """Print one row per cached representation, plus registered inputs and fine-tunes that have no cache yet.

    With `default_only`, only the inputs that ship with the repo (INPUT_REGISTRY, pretrained foundation models
    included): no fine-tune, alias or other weights-path cache.
    """
    npys = sorted(cache_dir.glob("*.npy")) if cache_dir.exists() else []
    if default_only:
        native = {_CACHE_STEMS.get(name, name) for name in INPUT_REGISTRY}
        npys = [npy for npy in npys if npy.stem in native]
        aliases, outdated, uncached_aliases = {}, {}, []
    else:
        aliases, outdated = _aliases_by_stem([npy.stem for npy in npys])
        # A fine-tune with nothing cached has no stem to match, so it would otherwise vanish from the table entirely:
        # list it too, at 0 molecules, so `se rep embed` has something to name.
        uncached_aliases = [a for a in sorted(load_aliases()) if a not in set(aliases.values())]
    show_alias = bool(aliases) or bool(uncached_aliases)
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False)
    table.add_column("Representation", style="bold", overflow="fold")
    if show_alias:
        table.add_column("Alias", overflow="fold")
    table.add_column("Molecules", justify="right")
    table.add_column("Dim", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Updated", no_wrap=True)
    if smiles is not None:
        table.add_column("Covers", justify="right")

    cached: set[str] = set()
    def _alias_cell(stem: str) -> list[str]:
        return [escape(aliases.get(stem, ""))] if show_alias else []

    for npy in npys:
        idx = npy.with_suffix(".idx")
        if not idx.exists():
            table.add_row(escape(npy.stem), *_alias_cell(npy.stem), "[red]no .idx[/]", "", _size(npy.stat().st_size), "")
            continue
        cached.add(npy.stem)
        indexed = idx.read_text().splitlines()
        shape = np.load(npy, mmap_mode="r").shape
        stale = "[red]mismatch[/]" if shape[0] != len(indexed) else str(shape[0])
        row = [
            escape(npy.stem),
            *_alias_cell(npy.stem),
            stale,
            str(shape[1]) if len(shape) > 1 else "?",
            _size(npy.stat().st_size + idx.stat().st_size),
            time.strftime("%Y-%m-%d %H:%M", time.localtime(npy.stat().st_mtime)),
        ]
        if smiles is not None:
            have = len(smiles.intersection(indexed))
            colour = "green" if have == len(smiles) else "yellow" if have else "red"
            row.append(f"[{colour}]{have}/{len(smiles)}[/]")
        table.add_row(*row)

    blank_cover = [f"[red]0/{len(smiles)}[/]"] if smiles is not None else []
    for name in INPUT_REGISTRY:
        if _CACHE_STEMS.get(name, name) not in cached:  # `unimol` caches as unimolv2_<size>
            table.add_row(f"[dim]{name}[/]", *([""] if show_alias else []), "[dim]not cached[/]", "", "", "", *blank_cover)
    specs = _finetune_specs() if uncached_aliases else {}
    for alias in uncached_aliases:
        # The spec is what `--input` wants; without a discoverable run (weights on another machine) there is
        # nothing to print there, and the Alias column already carries the name.
        label = escape(specs[alias]) if alias in specs else "-"
        # A cache from this path whose size or mtime differ: `featurize` won't read it, but say it is there.
        status = "[yellow]possibly outdated[/]" if alias in outdated else "[dim]not cached[/]"
        table.add_row(f"[dim]{label}[/]", *([escape(alias)] if show_alias else []), status, "", "", "", *blank_cover)
    console.print(f"[dim]cache dir:[/] {cache_dir}  [dim]Covers = cached molecules out of {len(smiles)} train+test[/]" if smiles is not None else f"[dim]cache dir:[/] {cache_dir}")
    console.print(table)
    if outdated:
        console.print(
            "[yellow]possibly outdated[/]: a cache exists for this weights path, but the weights' size or mtime "
            "differ from when it was embedded (retrained, or copied without timestamps: use `scp -p`). "
            "`se rep embed` re-embeds. Stale caches: "
            + "; ".join(f"{a}: {', '.join(stems)}" for a, stems in sorted(outdated.items()))
        )


_BASELINE = "morgan"
_METRIC_LEGEND = (
    "Probe/kNN R2: val R2 of ridge / 5-NN on the embedding (higher better). "
    "Recall: overlap of embedding and Morgan-Tanimoto 10-NN (higher better). "
    "EffRank: effective rank, low means collapse. "
    "Rough: 1-NN label difference over random-pair difference (lower smoother, <1 is locality). "
    "NN ratio: median held-out->train NN distance over train leave-one-out (1.0 = looks like train, "
    "below 1 = closer to train than train is to itself). "
    "Out: share of the held-out set beyond the train 95th-percentile NN distance (0.05 = like train). "
    "AUC: train-vs-held-out classifier AUROC (0.5 = indistinguishable). "
    "MMD p: permutation p-value, small = distributions differ. "
    "Err rho: Spearman of val NN distance vs probe error (positive = distance predicts failure)."
)


def _finite_rows(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        mask &= np.isfinite(a).all(axis=1)
    return mask


def _fmt(value: float, digits: int = 3) -> str:
    return "[dim]n/a[/]" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _reject_supervised(names: list[str], action: str) -> None:
    """Exit on a label-based input: this CLI has no fold to hold out, so it cannot build one honestly."""
    supervised = [n for n in names if is_supervised_input(n)]
    if supervised:
        print(
            f"Cannot {action} {supervised}: these are built from the training labels and a fold split, "
            "so they have no fold-independent cached form. Use them through `se run --input`, "
            "which holds a fold out for them.",
            file=sys.stderr,
        )
        sys.exit(1)


def _evaluate(args: argparse.Namespace) -> None:
    """Score embeddings on a train/val split: embedding quality plus train-to-val distance."""
    names = list(INPUT_REGISTRY) if args.evaluate == ["all"] else args.evaluate
    unknown = [n for n in names if not is_known_input(n)]
    if unknown:
        print(f"Unknown representation(s): {unknown}. Available: {list(INPUT_REGISTRY)} or chemprop[/path]", file=sys.stderr)
        sys.exit(1)
    _reject_supervised(names, "score")

    train_df, val_df = load_data(
        split_type=args.split,
        val_fraction=args.val_split,
        seed=args.seed,
        butina_cutoff=args.butina_cutoff,
        data_dir=args.data_dir,
    )
    scored = set(challenge().targets)
    targets = [c for c in train_df.columns if c in scored]
    if args.targets:
        missing = [t for t in args.targets if t not in targets]
        if missing:
            print(f"Unknown target(s): {missing}. Available: {targets}", file=sys.stderr)
            sys.exit(1)
        targets = args.targets
    console.print(
        f"[dim]split[/]={args.split}  [dim]seed[/]={args.seed}  "
        f"[dim]{len(train_df)} train / {len(val_df)} val molecules[/]  [dim]targets[/]={len(targets)}"
    )

    fp_train_all = featurize(train_df, [_BASELINE], args.cache_dir)
    fp_val_all = featurize(val_df, [_BASELINE], args.cache_dir)
    y_train_all = {t: train_df[t].cast(pl.Float64).to_numpy() for t in targets}
    y_val_all = {t: val_df[t].cast(pl.Float64).to_numpy() for t in targets}

    if args.test and not (args.data_dir / test_file()).exists():
        print(f"{args.data_dir / test_file()} not found, skipping the test distances (use --no-test to silence)", file=sys.stderr)
        args.test = False
    if args.test:
        # the model that is submitted trains on all of the scored file, so the test set is measured against all of it
        full_df = pl.concat([train_df, val_df])
        test_df = load_test(args.data_dir / test_file())
        fp_full_all = featurize(full_df, [_BASELINE], args.cache_dir)
        fp_test_all = featurize(test_df, [_BASELINE], args.cache_dir)
        console.print(f"[dim]test: {len(test_df)} molecules against all {len(full_df)} {train_file()} molecules[/]")

    rows: list[tuple[str, dict[str, float]]] = []
    test_rows: list[tuple[str, dict[str, float]]] = []
    baseline_shown = False
    for name in names:
        try:
            X_train_all = featurize(train_df, [name], args.cache_dir)
            X_val_all = featurize(val_df, [name], args.cache_dir)
            tr = _finite_rows(X_train_all, fp_train_all)
            va = _finite_rows(X_val_all, fp_val_all)
            if tr.sum() < 20 or va.sum() < 20:
                raise ValueError(f"only {tr.sum()} train / {va.sum()} val molecules have finite features")
            fp_train = fp_train_all[tr].astype(np.uint8)
            fp_val = fp_val_all[va].astype(np.uint8)
            if not baseline_shown:
                base, _ = fingerprint_shift(fp_train, fp_val)
                rows.append((f"{_BASELINE} Tanimoto (baseline)", {"nn_ratio": base["nn_ratio"], "frac_out": base["frac_out"]}))
                baseline_shown = True
            metrics = evaluate_embedding(
                X_train_all[tr],
                X_val_all[va],
                {t: y[tr] for t, y in y_train_all.items()},
                {t: y[va] for t, y in y_val_all.items()},
                fp_train,
                fp_val,
                max_samples=args.max_samples,
                seed=args.seed,
            )
            if args.test:
                X_full_all = featurize(full_df, [name], args.cache_dir)
                X_test_all = featurize(test_df, [name], args.cache_dir)
                full = _finite_rows(X_full_all, fp_full_all)
                tst = _finite_rows(X_test_all, fp_test_all)
                if full.sum() < 20 or tst.sum() < 20:
                    raise ValueError(f"only {full.sum()} train / {tst.sum()} test molecules have finite features")
                if not test_rows:
                    base, _ = fingerprint_shift(fp_full_all[full].astype(np.uint8), fp_test_all[tst].astype(np.uint8))
                    test_rows.append((f"{_BASELINE} Tanimoto (baseline)", base))
                test_metrics = evaluate_shift(
                    X_full_all[full], X_test_all[tst], max_samples=args.max_samples, seed=args.seed,
                )
                test_dropped = int((~tst).sum())
                test_rows.append((name + (f" (-{test_dropped} non-finite)" if test_dropped else ""), test_metrics))
        except Exception as exc:  # one failing representation should not stop the rest
            print(f"[{name}] failed: {exc}", file=sys.stderr)
            continue
        dropped = int((~tr).sum() + (~va).sum())
        rows.append((name + (f" (-{dropped} non-finite)" if dropped else ""), metrics))

    # separate tables so each fits an 80-column terminal without squeezing the names
    shift_columns = [("NN ratio", "nn_ratio", 2), ("Out", "frac_out", 3), ("AUC", "two_sample_auc", 3), ("MMD p", "mmd_p", 3)]
    groups = {
        "Embedding quality": (
            [
                ("Dim", "dim", 0), ("Probe R2", "probe_r2", 3), ("kNN R2", "knn_r2", 3),
                ("Recall", "recall@10", 3), ("EffRank", "eff_rank", 1), ("Rough", "roughness", 3),
            ],
            rows,
        ),
        "Train to val distance": ([*shift_columns, ("Err rho", "err_dist_rho", 3)], rows),
    }
    if args.test:
        groups[f"Train to test distance ({test_file()} vs all of {train_file()})"] = (shift_columns, test_rows)
    for title, (columns, group_rows) in groups.items():
        table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False, title=title, title_style="bold")
        table.add_column("Representation", style="bold", overflow="fold", min_width=12)
        for header, _, _ in columns:
            table.add_column(header, justify="right", no_wrap=True)
        for label, m in group_rows:
            is_baseline = label.endswith("(baseline)")
            table.add_row(
                f"[dim]{escape(label)}[/]" if is_baseline else escape(label),
                *(_fmt(m.get(key, float("nan")), digits) for _, key, digits in columns),
            )
        console.print()
        console.print(table)
    console.print(f"\n[dim]{_METRIC_LEGEND}[/]")


def main(argv: list[str] | None = None) -> None:
    """Entry point for the representations CLI (`se rep`)."""
    with clean_interrupt("se rep"):
        _run(argv)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Inspect, fill, or score the representation feature cache.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{list,embed,stats}")

    def shared(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"Directory containing {train_file()} and {test_file()}")
        sub.add_argument("--cache-dir", type=Path, default=FEATURE_DIR, help="Directory for cached feature matrices")
        standardization.add_argument(sub)

    listing = commands.add_parser("list", help="Show which representations are cached and how complete they are")
    listing.add_argument(
        "--default",
        action="store_true",
        help="Only the representations that ship with the repo, pretrained foundation models included; "
        "hide fine-tunes and other weights-path caches",
    )
    shared(listing)
    listing.set_defaults(run=_list)

    embed = commands.add_parser(
        "embed",
        help="Compute and cache representations for the train and test molecules (only uncached molecules are computed)",
    )
    embed.add_argument(
        "names",
        nargs="+",
        metavar="REPRESENTATION",
        help="A registered name, chemprop[/path/to/weights], unimol[/path/to/model_0.pth], atom_jepa[/path/encoder.pt], "
        "monroe[/path/to/checkpoint], chemberta[/path/encoder.pt], or 'all'",
    )
    shared(embed)
    embed.set_defaults(run=_embed)

    stats = commands.add_parser(
        "stats",
        help="Score representations on a train/val split: probe and kNN R2, neighbour recall, rank, roughness, shift",
    )
    stats.add_argument(
        "names",
        nargs="+",
        metavar="REPRESENTATION",
        help="A registered name, chemprop[/path/to/weights], or 'all'. Uses the cache, computing what is missing",
    )
    stats.add_argument(
        "--test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Also measure the blinded {DATA_DIR.name}/{test_file()} against all of {train_file()} "
        "(distance metrics only: NN ratio, Out, AUC, MMD p; no labels are needed). Default on; --no-test skips it",
    )
    stats.add_argument("--split", default="scaffold", choices=["random", "scaffold", "butina"], help="Split to score on (default: scaffold)")
    stats.add_argument("--val-split", type=float, default=0.2, help="Validation fraction")
    stats.add_argument("--seed", type=int, default=42, help="Seed for the split and the subsampling")
    stats.add_argument("--butina-cutoff", type=float, default=0.4, help="Tanimoto distance cutoff for --split butina")
    stats.add_argument("--targets", nargs="+", help="Label columns (default: the scored dataset's)")
    stats.add_argument(
        "--max-samples",
        type=int,
        default=3000,
        help="Cap on molecules used by the pairwise metrics (recall, rank, AUC)",
    )
    shared(stats)
    stats.set_defaults(run=_stats)
    return parser


def _list(args: argparse.Namespace) -> None:
    """`se rep list`: the cache, one row per representation."""
    smiles = set(_molecules(args.data_dir)["SMILES"].to_list()) if (args.data_dir / train_file()).exists() else None
    _check(args.cache_dir, smiles, default_only=args.default)


def _embed(args: argparse.Namespace) -> None:
    """`se rep embed`: fill the cache for the train and test molecules."""
    names = list(INPUT_REGISTRY) if args.names == ["all"] else args.names
    unknown = [n for n in names if not is_known_input(n)]
    if unknown:
        print(
            f"Unknown representation(s): {unknown}. Available: {list(INPUT_REGISTRY)} or chemprop[/path], "
            "unimol[/path], atom_jepa[/path], monroe[/path] or chemberta[/path]",
            file=sys.stderr,
        )
        sys.exit(1)
    _reject_supervised(names, "embed")
    molecules = _molecules(args.data_dir)
    console.print(f"Embedding {len(molecules)} train+test molecules")
    for name in names:
        try:
            features = featurize(molecules, [name], args.cache_dir)
        except Exception as exc:  # one failing representation should not stop the rest
            print(f"[{name}] failed: {exc}", file=sys.stderr)
            continue
        bad = int((~np.isfinite(features)).any(axis=1).sum())
        console.print(
            f"[green]✓[/] {escape(name)}: {features.shape[1]} dims"
            + (f", [yellow]{bad} molecules with non-finite values[/]" if bad else "")
        )


def _stats(args: argparse.Namespace) -> None:
    """`se rep stats`: score the representations named."""
    args.evaluate = args.names  # `_evaluate` reads the list off the namespace
    _evaluate(args)


def _run(argv: list[str] | None = None) -> None:
    """Parse the arguments and do the requested work."""
    parser = build_parser(Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "se rep")
    args = parser.parse_args(argv)
    standardization.set_mode(args.standardization)
    if getattr(args, "val_split", 0.5) <= 0.0 or getattr(args, "val_split", 0.5) >= 1.0:
        parser.error(f"--val-split must be in (0, 1), got {args.val_split}")
    args.run(args)


if __name__ == "__main__":
    main()
