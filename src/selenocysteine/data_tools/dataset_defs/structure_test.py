"""The structure arm's blinded set: 184 molecules with held-out PXR X-ray structures.

The challenge's second leaderboard asks for the bound pose of these molecules, not an activity. It carries no
labels and declares no training source; it is here so `se data list` shows the whole challenge and so the
molecules can be compared against the activity sets. Its identifier is the crystal structure code, which is
what a pose submission is keyed on.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec

REMOTE = "pxr-challenge_structure_TEST_BLINDED.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "structure_test.csv"

RENAMES = {"smiles": SMILES, "structure": NAME}
KEEP = (NAME, SMILES)

SPEC = DatasetSpec(
    name="structure_test",
    group="challenge",
    description="Blinded structure set (184 molecules with held-out X-ray structures)",
    order=80,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
)
