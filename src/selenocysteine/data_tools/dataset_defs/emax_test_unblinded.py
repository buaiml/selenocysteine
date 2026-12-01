"""The Emax test split with its labels released: saturation inhibition for the blinded molecules.

Same columns as the Emax train split (Emax vs positive control under TDI and direct conditions, per isoform),
so Emax predictions on the test molecules can be scored against it directly.

It declares no training source on purpose: these are the blinded molecules, so the merge's leakage filter
would drop all of it. It is for evaluation only.
"""

from selenocysteine.data_tools.dataset_spec import DatasetSpec
from selenocysteine.data_tools.fetchers import csv_from

URL = "hf://datasets/openadmet/cyp-challenge-train-test/cyp-challenge-TEST-UNBLINDED_Emax.csv"
FILE = "emax_test_unblinded.csv"

SPEC = DatasetSpec(
    name="emax_test_unblinded",
    group="challenge",
    description="Unblinded test split, Emax (TDI and direct conditions)",
    order=45,
    fetched=(FILE,),
    fetch=csv_from(URL, FILE),
)
