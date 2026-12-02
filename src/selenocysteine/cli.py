"""`se`: the one entry point, dispatching to the tool you name.

    se data list                      datasets: list, fetch, remove, alias, explore, compare
    se fm train --model chemeleon     foundation models: list, training-runs, train, embed, alias
    se rep embed chemeleon            the feature cache: list, embed, stats
    se models show tabpfn             the models `se run` takes: list, show
    se run --input morgan             train and score models
    se plot predictions.csv           redraw a run's plots
    se logs show 12                   previous runs
    se leaderboard download           leaderboard snapshots and the literature behind them

Every tool keeps its own parser, so `se run --help` is that tool's help. Dispatch is by
import, and each import is deferred, so `se logs` does not pay for rdkit or torch.
"""

import sys

_TOOLS = {
    "data": ("selenocysteine.data_tools.data_cli", "datasets: list, fetch, remove, alias, explore, compare"),
    "fm": ("selenocysteine.models.foundation_model", "foundation models: list, training-runs, train, embed, alias"),
    "rep": ("selenocysteine.data_tools.representations_cli", "the feature cache: list, embed, stats"),
    "models": ("selenocysteine.models.models_cli", "the models `se run --model` takes: list, show"),
    "run": ("selenocysteine.models.evaluate", "train and score models on a train/val split"),
    "plot": ("selenocysteine.models.plot_results", "redraw a run's plots from a saved predictions CSV"),
    "logs": ("selenocysteine.models.run_log", "previous runs: list, show"),
    "leaderboard": ("selenocysteine.data_tools.leaderboard_cli", "leaderboard snapshots, and the reports they link"),
}


def _usage() -> str:
    width = max(len(name) for name in _TOOLS)
    lines = [f"  se {name.ljust(width)}  {about}" for name, (_, about) in _TOOLS.items()]
    return "usage: se {" + ",".join(_TOOLS) + "} ...\n\n" + "\n".join(lines) + "\n\nAdd --help after a tool for its own flags."


def main(argv: list[str] | None = None) -> None:
    """Hand the rest of the command line to the named tool."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.split("\n\n")[0])
        print()
        print(_usage())
        return
    name, rest = argv[0], argv[1:]
    if name not in _TOOLS:
        sys.exit(f"se: unknown tool {name!r}\n{_usage()}")
    module = __import__(_TOOLS[name][0], fromlist=["main"])
    # argv[0] is what a tool prints as its program name; make it read `se <tool>`.
    sys.argv = [f"se {name}", *rest]
    module.main(rest)


if __name__ == "__main__":
    main()
