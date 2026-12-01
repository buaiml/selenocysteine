"""The TDI test split with its labels released: the blinded molecules, measured after preincubation.

Only CYP2D6 and CYP3A4 were read out on this split, so it carries those two isoforms rather than all four.

It declares no training source on purpose: every molecule here is in the blinded test split, so the merge's
leakage filter would drop all of it anyway. It is for evaluating a `tdi` head, not for training one.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec
from selenocysteine.data_tools.fetchers import csv_from

URL = "hf://datasets/openadmet/cyp-challenge-train-test/cyp-challenge-TEST-UNBLINDED_TDI.csv"
FILE = "tdi_test_unblinded.csv"

SPEC = DatasetSpec(
    name="tdi_test_unblinded",
    group="challenge",
    description="Unblinded test split, TDI conditions (CYP2D6 and CYP3A4)",
    order=35,
    fetched=(FILE,),
    fetch=csv_from(URL, FILE),
)
