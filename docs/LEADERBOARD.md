# Leaderboard and literature

*Draft.*

Once submissions are live, the challenge's leaderboard is itself data: who scored what, and — through the
method report each entrant links — how. Two commands snapshot it and pull everything it points at.

```bash
se leaderboard download            # save a snapshot of each leaderboard in the challenge Space
se leaderboard download --list     # which leaderboards the Space has
se leaderboard download --all      # every leaderboard
se leaderboard download --select final
se leaderboard scrape --fetch         # snapshot, then download every linked report and repo
se leaderboard scrape --list          # what has been pulled
se leaderboard scrape --open-code     # open the cloned submissions
```

The Space comes from `CHALLENGE_URL` in `.env` (default `openadmet/cyp-challenge`), or `--url`.

`se leaderboard scrape` reads the latest snapshot of each leaderboard from `se leaderboard download` (or `--fetch`es new ones)
and downloads every `Model Report Link` into `results/leaderboard_lit/<space>/<user>/<target>/`. Git repositories
(GitHub, gists, Hugging Face, tangled, GitLab, Codeberg, Bitbucket, and any other URL that answers `git ls-remote`)
are shallow-cloned at the linked commit or branch, with files over `--max-mb` (default 5) and Git LFS files never
downloaded. Nothing over 50 MB is fetched: larger pages and files are refused, and a clone is aborted once the repo
passes 50 MB (both show up as failures). Google Docs are
exported as text, Drive files downloaded, and every other page saved as `page.html` plus parsed `page.txt` and
`links.txt`. `index.csv` records each link's status; `FAILURES.md` lists the ones that failed (HTTP 403/404, missing
repos, timeouts) or came back nearly empty (login walls, JavaScript-only pages). Reruns retry only what failed.

Snapshots are what make a late leaderboard reading reproducible: the Space changes, the saved tables do
not. Anything ported out of another entrant's submission belongs in `THIRD_PARTY_NOTICES.md` with its
commit and license — `cyp_mech_v1` and `nn_features` both came in this way.
