"""Auxiliary fixture datasets: one in-house, two external, one log-scaled.

They carry the source shapes the merge tests exercise -- an in-house source keyed on
Molecule_Name, external sources joined on the InChIKey block, and a log10(x+1) head -- under the
names those tests use.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

from .train import _unfetchable

SPEC = DatasetSpec(
    name="p450_family",
    group="auxiliary",
    description="Fixture external affinity, pivoted into per-protein heads",
    order=70,
    fetched=("family_heads.csv",),
    fetch=_unfetchable,
    sources={
        "chembl": Source(
            kind="external",
            heads=[(r"^(.+)_pIC50_chembl$", "{}-ChEMBL")],
            description="pIC50 across the P450 family",
        ),
        "bindingdb": Source(
            kind="external",
            heads=[(r"^(.+)_pIC50_bindingdb$", "{}-BindingDB")],
            description="pIC50 across the P450 family",
        ),
    },
)
