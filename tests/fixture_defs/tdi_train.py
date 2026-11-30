"""Auxiliary fixture datasets: one in-house, two external, one log-scaled.

They carry the source shapes the merge tests exercise -- an in-house source keyed on
Molecule_Name, external sources joined on the InChIKey block, and a log10(x+1) head -- under the
names those tests use.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

from .train import _unfetchable

SPEC = DatasetSpec(
    name="tdi_train",
    group="challenge",
    description="Fixture time-dependent inhibition (TDI) split",
    order=30,
    fetched=("tdi_train.csv",),
    fetch=_unfetchable,
    sources={
        "tdi": Source(
            kind="inhouse",
            heads=[(r"^(.+)_pIC50_TDI_condition$", "{}-TDI")],
            description="pIC50 under time-dependent-inhibition conditions",
        ),
    },
)
