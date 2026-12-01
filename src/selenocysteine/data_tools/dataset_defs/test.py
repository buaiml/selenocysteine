"""The ExpansionRx challenge's blinded test split: molecules only, no labels.

It declares no training source. It is the prediction target, and it is also the reference the merge uses to drop
training molecules whose skeleton appears here.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec
from selenocysteine.data_tools.fetchers import csv_from

from ._normalize import KEYS, derive_split

URL = "hf://datasets/openadmet/openadmet-expansionrx-challenge-test-data-blinded/expansion_data_test_blinded.csv"
RAW = "expansionrx_test_blinded_raw.csv"
FILE = "test.csv"

SPEC = DatasetSpec(
    name="test",
    group="challenge",
    description="ExpansionRx blinded test split",
    order=20,
    fetched=(RAW,),
    fetch=csv_from(URL, RAW),
    derived=(FILE,),
    derive=derive_split(RAW, FILE, KEYS),
)
