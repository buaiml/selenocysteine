"""Selenocysteine: faster iteration on small-molecule property blind challenges.

Three packages, one job each:

    data_tools       datasets, splits, feature cache, leaderboard
    models           training, evaluation, ensembling, run logs
    representations  the featurizers themselves

Every command is a subcommand of `se` (`se data list`, `se run --input morgan`);
`selenocysteine.cli` dispatches them.
"""
