"""Pieces shared by the OpenADMET PXR induction challenge datasets.

Private to this folder: the leading underscore keeps discovery from treating it as a dataset.

Every table in `openadmet/pxr-challenge-train-test` is fetched raw and then reshaped by a derive step, so a
changed reshape is re-run with `se data fetch NAME` without touching the network. The reshape does two jobs:

  columns   the challenge files key molecules on `Molecule Name`, with assay units in the column titles
            (`Emax_estimate (log2FC vs. baseline)`). The merge and the evaluators key on `Molecule_Name` and
            match heads with regexes, so the derive step renames to identifier-safe column names.
  columns kept
            the raw tables carry standard errors, confidence bounds, plate metadata and yields. Only the
            columns a model reads survive into the model-ready file; the raw file keeps the rest.
  numbers   every kept column but the identifier and the SMILES is a measurement, so it is cast to a float.
            The HT-chemistry tables write `no data` and `-` where a curve could not be fitted, which would
            otherwise type the whole column as text and fail the merge's averaging; they become nulls, which
            the merge already drops.
"""

from pathlib import Path

from selenocysteine.data_tools.dataset_spec import Step
from selenocysteine.data_tools.fetchers import csv_from

REPO = "hf://datasets/openadmet/pxr-challenge-train-test"
RAW_DIR = "pxr_raw"

NAME = "Molecule_Name"
SMILES = "SMILES"


def raw_csv(remote: str, local: str) -> Step:
    """Fetch step: download one of the challenge's CSVs to `pxr_raw/<local>`."""
    return csv_from(f"{REPO}/{remote}", f"{RAW_DIR}/{local}")


def reshape(raw: str | tuple[str, ...], out: str, renames: dict[str, str], keep: tuple[str, ...]) -> Step:
    """Derive step: rename columns, keep `keep`, write `out`.

    `raw` may name several files (the unblinded test labels arrive one phase at a time); they are stacked in
    the order given, over the union of their columns.
    """
    raws = (raw,) if isinstance(raw, str) else raw

    def derive(data_dir: Path) -> None:
        import polars as pl

        frames = []
        for name in raws:
            frame = pl.read_csv(data_dir / RAW_DIR / name, infer_schema_length=None)
            frame = frame.rename({old: new for old, new in renames.items() if old in frame.columns})
            missing = [c for c in keep if c not in frame.columns]
            if missing:
                raise ValueError(f"{name}: expected column(s) {', '.join(missing)}; it has {', '.join(frame.columns)}")
            labels = [c for c in keep if c not in (NAME, SMILES)]
            frames.append(frame.select(keep).with_columns(pl.col(labels).cast(pl.Float64, strict=False)))
        table = pl.concat(frames, how="vertical") if len(frames) > 1 else frames[0]
        table = table.filter(pl.col(SMILES).is_not_null() & (pl.col(SMILES).str.strip_chars() != ""))
        path = data_dir / out
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_csv(path)

    return derive
