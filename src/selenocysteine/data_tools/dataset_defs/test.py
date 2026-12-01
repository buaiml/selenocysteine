"""The PXR challenge's blinded test split: 513 molecules, no labels.

It declares no training source. It is the prediction target, and it is also the reference the merge uses to
drop training molecules whose skeleton appears here.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec

REMOTE = "pxr-challenge_TEST_BLINDED.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "test.csv"

SPEC = DatasetSpec(
    name="test",
    group="challenge",
    description="Blinded test split (513 molecules)",
    order=20,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, {"Molecule Name": NAME}, (NAME, SMILES)),
)
