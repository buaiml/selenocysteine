"""Emax train split: how far induction goes at saturation, on the molecules of the scored train split.

Two readouts of the same plateau, both from the primary assay table: `Emax` is log2 fold change over the
baseline, `Emax_vs_pos_ctrl` the same plateau as a fraction of the positive control. Auxiliary heads, never
pooled with the scored pEC50.
"""

from selenocysteine.data_tools.dataset_defs._pxr import NAME, SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_TRAIN.csv"
LOCAL = "pxr-challenge_TRAIN_emax.csv"
RAW = f"pxr_raw/{LOCAL}"
FILE = "emax_train.csv"

RENAMES = {
    "Molecule Name": NAME,
    "Emax_estimate (log2FC vs. baseline)": "Emax",
    "Emax.vs.pos.ctrl_estimate (dimensionless)": "Emax_vs_pos_ctrl",
}
KEEP = (NAME, SMILES, "Emax", "Emax_vs_pos_ctrl")

SPEC = DatasetSpec(
    name="emax_train",
    group="challenge",
    description="Emax train split (log2 fold change, and vs positive control)",
    order=30,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, LOCAL),
    derived=(FILE,),
    derive=reshape(LOCAL, FILE, RENAMES, KEEP),
    sources={
        "emax": Source(
            kind="inhouse",
            heads=[(r"^(Emax|Emax_vs_pos_ctrl)$", "PXR-{}")],
            description="PXR induction Emax: log2FC over baseline, and vs positive control",
        ),
    },
)
