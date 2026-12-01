"""PXR-null counter-assay train split: the same molecules through the assay without the receptor.

What this measures is reporter signal that is not PXR induction (cytotoxicity, luciferase artefacts), so a
model can learn to tell a real induction curve from an assay one. Auxiliary heads, never pooled with the
scored pEC50.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_counter-assay_TRAIN.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "counter_assay_train.csv"

RENAMES = {
    "Molecule Name": NAME,
    "pEC50": "Counter_pEC50",
    "Emax_estimate (log2FC vs. baseline)": "Counter_Emax",
}
KEEP = (NAME, SMILES, "Counter_pEC50", "Counter_Emax")

SPEC = DatasetSpec(
    name="counter_assay_train",
    group="challenge",
    description="PXR-null counter-assay train split (pEC50, Emax)",
    order=40,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
    sources={
        "counter_assay": Source(
            kind="inhouse",
            heads=[(r"^Counter_(pEC50|Emax)$", "PXR-Counter-{}")],
            description="PXR-null counter assay: receptor-independent reporter response",
        ),
    },
)
