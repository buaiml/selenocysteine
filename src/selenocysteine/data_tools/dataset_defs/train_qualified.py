"""The ExpansionRx train split with its censoring modifiers (`<`, `>`, `=`) and InChIKeys.

Same molecules and labels as `train`, plus one `{endpoint}_modifier` column per endpoint saying whether a value
is exact or a bound. It declares no training source: the labels are already in `train`, and this is for
inspecting or filtering censored measurements.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec
from selenocysteine.data_tools.fetchers import csv_from

from ._normalize import KEYS, LABELS, MODIFIERS, derive_split

URL = "hf://datasets/openadmet/openadmet-expansionrx-challenge-train-data/expansion_data_train_raw.csv"
RAW = "expansionrx_train_qualified_raw.csv"
FILE = "train_qualified.csv"

SPEC = DatasetSpec(
    name="train_qualified",
    group="challenge",
    description="ExpansionRx train split with censoring modifiers and InChIKeys",
    order=15,
    fetched=(RAW,),
    fetch=csv_from(URL, RAW),
    derived=(FILE,),
    derive=derive_split(RAW, FILE, KEYS | LABELS | MODIFIERS | {"INCHIKEY": "InChIKey"}),
)
