"""The ExpansionRx challenge's train split: nine ADMET endpoints, the scored labels."""

from selenocysteine.data_tools.dataset_spec import DatasetSpec, Source
from selenocysteine.data_tools.fetchers import csv_from

from ._normalize import HEAD_PATTERN, KEYS, LABELS, derive_split

URL = "hf://datasets/openadmet/openadmet-expansionrx-challenge-train-data/expansion_data_train.csv"
RAW = "expansionrx_train_raw.csv"
FILE = "train.csv"

SPEC = DatasetSpec(
    name="train",
    group="challenge",
    description="ExpansionRx train split (LogD, KSOL, CLint, Caco-2, protein binding)",
    order=10,
    fetched=(RAW,),
    fetch=csv_from(URL, RAW),
    derived=(FILE,),
    derive=derive_split(RAW, FILE, KEYS | LABELS),
    # The scored dataset: `datasets.challenge()` resolves to this, and every evaluator reads its targets,
    # columns and blind set from here instead of holding its own copy.
    scored=True,
    targets=tuple(LABELS.values()),
    blind="test",
    sources={
        "challenge": Source(
            kind="inhouse",
            heads=[(HEAD_PATTERN, "{}")],
            description="scored heads: the nine ExpansionRx endpoints (always included)",
        ),
    },
)
