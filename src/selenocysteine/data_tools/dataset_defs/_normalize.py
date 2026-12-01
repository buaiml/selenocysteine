"""Column normalization shared by the ExpansionRx challenge splits.

The challenge CSVs name the molecule column `Molecule Name` and use spaces and `>` in label names
(`Caco-2 Permeability Papp A>B`). The merge keys on `Molecule_Name` and matches head patterns against
column names, so each split's derive step runs its raw table through here first.
"""

from __future__ import annotations

from pathlib import Path

NAME = "Molecule_Name"

# raw label column -> normalized label column, in the challenge's reporting order
LABELS = {
    "LogD": "LogD",
    "KSOL": "KSOL",
    "MLM CLint": "MLM_CLint",
    "HLM CLint": "HLM_CLint",
    "Caco-2 Permeability Efflux": "Caco2_Efflux",
    "Caco-2 Permeability Papp A>B": "Caco2_Papp_AB",
    "MPPB": "MPPB",
    "MBPB": "MBPB",
    "MGMB": "MGMB",
}

KEYS = {"Molecule Name": NAME, "SMILES": "SMILES"}

# raw modifier column (`<`, `>`, `=`) -> normalized name, carried by the raw train table only
MODIFIERS = {f"{raw} modifier": f"{norm}_modifier" for raw, norm in LABELS.items()}

# One regex matching exactly the normalized label columns, for a Source's heads.
HEAD_PATTERN = r"^(" + "|".join(LABELS.values()) + r")$"


def normalize(src: Path, dst: Path, columns: dict[str, str]) -> None:
    """Read `src`, keep and rename `columns`, cast labels to float, write `dst`."""
    import polars as pl

    frame = pl.read_csv(src, infer_schema_length=None)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{src.name} has no column(s) {', '.join(missing)}; it has {', '.join(frame.columns)}")
    out = frame.select(list(columns)).rename(columns)
    labels = [c for c in out.columns if c in LABELS.values()]
    out = out.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in labels])
    out = out.filter(pl.col("SMILES").is_not_null() & (pl.col("SMILES").str.strip_chars() != ""))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(dst)


def derive_split(raw: str, out: str, columns: dict[str, str]):
    """A derive step that normalizes `raw` into `out`, both relative to the data directory."""

    def derive(data_dir: Path) -> None:
        normalize(data_dir / raw, data_dir / out, columns)

    return derive
