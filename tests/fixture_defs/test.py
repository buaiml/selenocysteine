"""The blinded split the scored dataset points at: molecules only, no labels."""

from selenocysteine.data_tools.dataset_spec import DatasetSpec

from .train import _unfetchable

FILE = "test.csv"

SPEC = DatasetSpec(
    name="test",
    group="challenge",
    description="Fixture blinded test split",
    order=20,
    fetched=(FILE,),
    fetch=_unfetchable,
)
