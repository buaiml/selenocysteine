"""The 96-compound semi-pure HT-chemistry set: the same chemistry as the crudes, purified.

The purified counterpart of `htchem_crudes_train`, so it says how much of the crude signal survives
purification. Same shape, same external join on the InChIKey connectivity block.
"""

from selenocysteine.data_tools.dataset_defs._pxr import SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_96-compound-uscale-semi-pure_TRAIN.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "htchem_semi_pure_train.csv"

RENAMES = {
    "Corrected Semi-Pure pEC50 (log)": "SemiPure_pEC50",
    "Semi-Pure Emax normalized": "SemiPure_Emax",
}
KEEP = (SMILES, "SemiPure_pEC50", "SemiPure_Emax")

SPEC = DatasetSpec(
    name="htchem_semi_pure_train",
    group="challenge",
    description="HT-chemistry semi-pure 96-compound set, yield-corrected pEC50 and Emax",
    order=70,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
    sources={
        "htchem_semi_pure": Source(
            kind="external",
            heads=[(r"^(SemiPure)_(?:pEC50)$", "PXR-{}-pEC50"), (r"^(SemiPure)_(?:Emax)$", "PXR-{}-Emax")],
            description="semi-pure HT-chemistry set: yield-corrected PXR pEC50 and Emax",
        ),
    },
)
