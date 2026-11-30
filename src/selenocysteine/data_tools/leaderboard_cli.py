"""`se leaderboard`: snapshot the challenge leaderboards, and fetch what they link to.

Two halves, because they answer different questions and age differently:

    leaderboard download    save a snapshot of each leaderboard in the challenge Space
    leaderboard scrape      download every method report and repo linked from the saved snapshots

The Space changes; a saved snapshot does not, which is what makes a late reading of the
leaderboard reproducible. `scrape` reads the latest snapshot of each leaderboard (or fetches
new ones with --fetch) and pulls the linked literature and code beside it.
"""

import argparse
import sys

from selenocysteine.models.run_log import clean_interrupt

_USAGE = "se leaderboard {download,scrape} [options]  (add --help after the subcommand)"


def main(argv: list[str] | None = None) -> None:
    """Entry point for `se leaderboard`; each subcommand owns its own flags."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print(f"usage: {_USAGE}")
        return
    command, rest = argv[0], argv[1:]
    if command == "download":
        from selenocysteine.data_tools import download_leaderboard

        with clean_interrupt("se leaderboard download"):
            download_leaderboard.main(rest)
        return
    if command == "scrape":
        from selenocysteine.data_tools import leaderboard_lit

        with clean_interrupt("se leaderboard scrape"):
            leaderboard_lit.main(rest)
        return
    sys.exit(f"se leaderboard: unknown command {command!r}\nusage: {_USAGE}")
