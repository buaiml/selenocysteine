"""The PXR challenge's primary assay train split: the scored labels.

Over 11,000 compounds in a high-fidelity in-house PXR induction assay. `pEC50` is the scored readout: the
challenge's leaderboard takes SMILES, molecule name and pEC50. Emax is measured on the same molecules and
lives in its own dataset (`emax_train`) so that this, the scored dataset, declares exactly one source.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_TRAIN.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "train.csv"

RENAMES = {"Molecule Name": NAME}
KEEP = (NAME, SMILES, "pEC50")

SPEC = DatasetSpec(
    name="train",
    group="challenge",
    description="Primary PXR induction train split (pEC50)",
    order=10,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
    # The scored dataset: `datasets.challenge()` resolves to this, and every evaluator reads its targets,
    # columns and blind set from here instead of holding its own copy.
    scored=True,
    targets=("pEC50",),
    blind="test",
    sources={
        "challenge": Source(
            kind="inhouse",
            heads=[(r"^(pEC50)$", "PXR-{}")],
            description="scored head: PXR induction pEC50 (always included)",
        ),
    },
)
