"""A fixture dataset whose labels are binary, for the classification path through the merge."""

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

from .train import _unfetchable

SPEC = DatasetSpec(
    name="tdc_hlm",
    group="metabolism",
    description="Fixture binary stability labels",
    order=110,
    fetched=("metabolism/tdc_hlm.csv",),
    fetch=_unfetchable,
    sources={
        "tdc_hlm": Source(
            kind="external",
            heads=[(r"^(Y)$", "HLM-TDC")],
            task="classification",
            description="binary stability label",
        ),
    },
)
