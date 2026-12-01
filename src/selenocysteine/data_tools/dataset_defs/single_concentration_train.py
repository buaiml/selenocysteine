"""Single-concentration screen: log2 fold change at one concentration, one row per (molecule, plate).

Wide coverage, one point per curve. Its `Molecule Name` column is empty for most rows (library compounds
that never got an OADMET name), so it joins as an external source on the InChIKey connectivity block rather
than on the molecule name, and repeated measurements of one molecule are collapsed by that join.
"""

from selenocysteine.data_tools.dataset_defs._pxr import SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_single_concentration_TRAIN.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "single_concentration_train.csv"

RENAMES = {"log2_fc_estimate": "SingleConc_log2fc"}
KEEP = (SMILES, "SingleConc_log2fc")

SPEC = DatasetSpec(
    name="single_concentration_train",
    group="challenge",
    description="Single-concentration screen (log2 fold change)",
    order=50,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
    sources={
        "single_conc": Source(
            kind="external",
            heads=[(r"^(SingleConc)_log2fc$", "PXR-{}-log2fc")],
            description="log2 fold change at one concentration, PXR induction",
        ),
    },
)
