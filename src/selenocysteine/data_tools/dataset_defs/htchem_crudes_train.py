"""Direct-to-biology screen of crude reaction mixtures (HT chemistry libraries).

Crudes assayed without purification, so the potency is corrected for the measured product yield: the
`Corrected Crude pEC50` column is the one worth training on. Noisier than the primary assay and carrying no
molecule names, so it joins as an external source on the InChIKey connectivity block.
"""

from selenocysteine.data_tools.dataset_defs._pxr import SMILES, raw_csv, reshape
from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

REMOTE = "pxr-challenge_htchem-libraries_TRAIN.csv"
RAW = f"pxr_raw/{REMOTE}"
FILE = "htchem_crudes_train.csv"

RENAMES = {
    "Corrected Crude pEC50 (log)": "Crude_pEC50",
    "Crude Emax normalized": "Crude_Emax",
}
KEEP = (SMILES, "Crude_pEC50", "Crude_Emax")

SPEC = DatasetSpec(
    name="htchem_crudes_train",
    group="challenge",
    description="HT-chemistry crude mixtures, yield-corrected pEC50 and Emax",
    order=60,
    fetched=(RAW,),
    fetch=raw_csv(REMOTE, REMOTE),
    derived=(FILE,),
    derive=reshape(REMOTE, FILE, RENAMES, KEEP),
    sources={
        "htchem_crudes": Source(
            kind="external",
            heads=[(r"^(Crude)_(?:pEC50)$", "PXR-{}-pEC50"), (r"^(Crude)_(?:Emax)$", "PXR-{}-Emax")],
            description="direct-to-biology crudes: yield-corrected PXR pEC50 and Emax",
        ),
    },
)
