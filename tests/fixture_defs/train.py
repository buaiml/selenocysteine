"""The scored dataset: four targets, a blind split, no network."""

from pathlib import Path

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source

SUFFIX = "_pIC50_direct_inhibition"
FILE = "train.csv"


def _unfetchable(_data_dir: Path) -> None:
    raise RuntimeError("tests/fixture_defs is a fixture: write the rows the test needs instead of fetching")


SPEC = DatasetSpec(
    name="train",
    group="challenge",
    description="Fixture scored dataset (pIC50 per isoform)",
    order=10,
    fetched=(FILE,),
    fetch=_unfetchable,
    scored=True,
    targets=tuple(f"CYP{iso}{SUFFIX}" for iso in ("1A2", "2C9", "2D6", "3A4")),
    label_suffix=SUFFIX,
    blind="test",
    sources={
        "challenge": Source(
            kind="inhouse",
            heads=[(r"^(.+)_pIC50_direct_inhibition$", "{}-Direct")],
            description="scored heads: direct-inhibition pIC50 (always included)",
        ),
    },
)
