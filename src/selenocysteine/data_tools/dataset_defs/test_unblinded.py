"""The blinded test molecules with their labels released, phase 1 and phase 2 stacked.

Same scored column as the train split (`pEC50`), so a model's blind predictions can be scored against it
directly with `se run --unblinded`. The two phases are disjoint subsets of the 513 blinded molecules; the
reshape stacks them in phase order.

It declares no training source on purpose. Every molecule here is in the blinded test split, so the merge's
leakage filter would drop all of it anyway; it is for evaluation only.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec
from pathlib import Path

PHASE_1 = "pxr-challenge_TEST_PHASE_1_UNBLINDED.csv"
PHASE_2 = "pxr-challenge_TEST_PHASE_2_UNBLINDED.csv"
RAW = (f"pxr_raw/{PHASE_1}", f"pxr_raw/{PHASE_2}")
FILE = "test_unblinded.csv"


def _fetch(data_dir: Path) -> None:
    for remote in (PHASE_1, PHASE_2):
        raw_csv(remote, remote)(data_dir)


SPEC = DatasetSpec(
    name="test_unblinded",
    group="challenge",
    description="Unblinded test labels, phases 1 and 2 (pEC50)",
    order=25,
    fetched=RAW,
    fetch=_fetch,
    derived=(FILE,),
    derive=reshape((PHASE_1, PHASE_2), FILE, {"Molecule Name": NAME}, (NAME, SMILES, "pEC50")),
)
