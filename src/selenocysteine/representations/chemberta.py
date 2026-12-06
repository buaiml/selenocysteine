"""ChemBERTa-2 SMILES language-model representations.

ChemBERTa-2 (Ahmad et al., 2022, https://arxiv.org/abs/2209.01712) is a RoBERTa encoder pretrained on
SMILES strings from PubChem. The checkpoint used here is the masked-language-modelling one trained on
the 77M-molecule corpus, `DeepChem/ChemBERTa-77M-MLM`: 3 layers, 384-dim hidden state, a 600-token
SMILES vocabulary. (The 77M in the name counts the pretraining molecules, not the parameters: the
encoder itself is ~3M.)

A molecule's embedding is the mean of the final hidden states over its non-padding tokens, which is the
pooling the ChemBERTa-2 paper reports for its frozen-encoder baselines; the MLM head is not used.

Selected as `chemberta` for the pretrained encoder, or `chemberta[/path/to/encoder.pt]` (or
`chemberta[alias]`, see foundation_alias) for an encoder written by `se fm train --model chemberta`,
wherever an input name is accepted.
"""

import re
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl
from rdkit import Chem
from tqdm import tqdm

from selenocysteine.representations.base import Representation
from selenocysteine.representations.foundation_alias import resolve_alias

MODEL_ID = "DeepChem/ChemBERTa-77M-MLM"
PRETRAINED_CACHE_STEM = "chemberta_77m_mlm"
_OUTPUT_DIM = 384
_MAX_LENGTH = 512  # the checkpoint's max_position_embeddings is 515, 512 usable after the <s>/</s> pair
_BATCH_SIZE = 64
_SPEC = re.compile(r"^chemberta\[(.+)\]$")


def parse_spec(name: str) -> Path | None:
    """Return the weights path of a `chemberta[/path]` or `chemberta[alias]` input name, or None if it isn't one."""
    match = _SPEC.match(name)
    return Path(resolve_alias(match.group(1))).expanduser() if match else None


def cache_prefix(name: str) -> str:
    """The cache stem without the weights' size and mtime, derived from the path alone (no filesystem access)."""
    path = parse_spec(name)
    if path is None:
        raise ValueError(f"not a chemberta[...] input: {name!r}")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(path.resolve())).strip("_")[-80:]
    return f"chemberta_{slug}"


def cache_name(name: str) -> str:
    """Filesystem-safe cache stem for a spec, so the cache is keyed by the weights, not just 'chemberta'.

    Includes size and mtime: retraining to the same path must not reuse stale embeddings.
    """
    stat = parse_spec(name).stat()
    return f"{cache_prefix(name)}_{stat.st_size}_{int(stat.st_mtime)}"


def load_encoder(path: Path | None = None):
    """The pretrained ChemBERTa-2 encoder, or the fine-tuned one saved at `path` by `se fm train`.

    A fine-tuned `encoder.pt` holds the base model id it started from and the encoder's state dict; the
    regression head sits in `head.pt` and is not loaded, so an encoder embeds the same way whether or not
    it was fine-tuned.
    """
    import torch
    from transformers import AutoModel

    # add_pooling_layer=False: the checkpoint has no pooler, and a randomly initialised one would otherwise
    # join the fine-tuning optimizer while contributing nothing (the embeddings are mean-pooled token states).
    if path is None:
        return AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    if not path.exists():
        raise FileNotFoundError(f"chemberta weights not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "encoder" not in checkpoint:
        raise ValueError(f"{path} is not a chemberta encoder written by `se fm train --model chemberta`")
    model = AutoModel.from_pretrained(checkpoint.get("base_model") or MODEL_ID, add_pooling_layer=False)
    model.load_state_dict(checkpoint["encoder"])
    return model


def load_tokenizer():
    """The ChemBERTa-2 SMILES tokenizer (shared by the pretrained and every fine-tuned encoder)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_ID)


class ChemBERTa(Representation):
    """384-dim mean-pooled embeddings from ChemBERTa-2: pretrained, or the fine-tuned encoder at `path`.

    Invalid SMILES produce an all-NaN row.
    """

    name: ClassVar[str] = "chemberta"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            import torch

            model = load_encoder(self.path)
            model.eval()
            self._model = model.to("cuda" if torch.cuda.is_available() else "cpu")
            self._tokenizer = load_tokenizer()

    def transform(self, smiles: pl.Series) -> np.ndarray:
        """Return a (n_molecules, 384) float64 array of ChemBERTa-2 embeddings."""
        import torch

        self._ensure_loaded()
        smiles_list = smiles.to_list()
        out = np.full((len(smiles_list), _OUTPUT_DIM), np.nan, dtype=np.float64)

        for start in tqdm(range(0, len(smiles_list), _BATCH_SIZE), desc="ChemBERTa-2 embeddings", unit="batch"):
            chunk = smiles_list[start : start + _BATCH_SIZE]
            valid = [i for i, smi in enumerate(chunk) if isinstance(smi, str) and Chem.MolFromSmiles(smi) is not None]
            if not valid:
                continue
            with torch.no_grad():
                embeddings = embed_batch(self._model, self._tokenizer, [chunk[i] for i in valid]).cpu().numpy()
            for row, i in enumerate(valid):
                out[start + i] = embeddings[row]

        return out


def embed_batch(model, tokenizer, smiles: list[str]):
    """Mean-pooled final hidden states for a batch of SMILES, as a (len(smiles), hidden) tensor on the model's device.

    Padding tokens are excluded from the mean, so a short molecule in a long batch embeds the same as it does
    alone. Gradients flow, so the fine-tuning backend uses this too.
    """
    encoded = tokenizer(smiles, padding=True, truncation=True, max_length=_MAX_LENGTH, return_tensors="pt")
    device = next(model.parameters()).device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    hidden = model(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
