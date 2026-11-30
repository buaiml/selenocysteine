"""Auxiliary fixture datasets: one in-house, two external, one log-scaled.

They carry the source shapes the merge tests exercise -- an in-house source keyed on
Molecule_Name, external sources joined on the InChIKey block, and a log10(x+1) head -- under the
names those tests use.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

from .train import _unfetchable

SPEC = DatasetSpec(
    name="expansionrx",
    group="metabolism",
    description="Fixture microsomal CLint, log10(x + 1)",
    order=100,
    fetched=("metabolism/expansionrx.csv",),
    fetch=_unfetchable,
    sources={
        "expansionrx": Source(
            kind="external",
            heads=[(r"^(HLM|MLM) CLint$", "{}-ExpansionRx")],
            log10p1=True,
            description="microsomal CLint (human, mouse), log10(x+1)",
        ),
    },
)
