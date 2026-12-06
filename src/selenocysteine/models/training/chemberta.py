"""ChemBERTa-2 backend: fine-tune the pretrained SMILES language model jointly on the listed datasets.

One model per (learning rate, seed) with every head at once. Missing labels are masked in the loss, so molecules
measured by only one source still train that head. The encoder is `DeepChem/ChemBERTa-77M-MLM`, the
masked-language-modelling ChemBERTa-2 checkpoint (see representations.chemberta); the MLM head is dropped and a
fresh regression head is fitted on the mean-pooled token states.

Validation works as it does for the other Python-API backends: the labelled training molecules are split by
scaffold into a fit set and a holdout, the model trains on the fit set, early-stops on the holdout's masked MAE,
and the best epoch's weights are kept. The pinned challenge val split is never used for epoch selection; it is
only scored and written out.

  fm train --model chemberta --datasets challenge pubchem:CYP1A2

Each run writes `encoder.pt` (loadable as the `chemberta[path]` input) and `head.pt`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from selenocysteine.data_tools.merge_datasets import parse_dataset_specs
from selenocysteine.data_tools.paths import RESULTS_DIR
from selenocysteine.models.training.atom_jepa import batches, masked_abs_error, snapshot, split_holdout
from selenocysteine.models.training.base import Backend
from selenocysteine.models.training.common import prepare_joint_split, resolve_init, write_val_outputs
from selenocysteine.models.training.unimol import check_cuda, set_seed
from selenocysteine.representations.chemberta import MODEL_ID, embed_batch, load_encoder, load_tokenizer

_CLIP_NORM = 1.0


def _forward(model, head, tokenizer, smiles: np.ndarray, idx: np.ndarray) -> torch.Tensor:
    return head(embed_batch(model, tokenizer, [str(s) for s in smiles[idx]]))


def _holdout_mae(model, head, tokenizer, smiles: np.ndarray, y: torch.Tensor, batch_size: int) -> float:
    """Mean over heads of the masked MAE (standardized labels); heads without a holdout label don't count."""
    model.eval()
    head.eval()
    err = torch.zeros(y.shape[1])
    count = torch.zeros(y.shape[1])
    with torch.no_grad():
        for idx in batches(len(smiles), batch_size, None):
            e, c = masked_abs_error(_forward(model, head, tokenizer, smiles, idx).float().cpu(), y[idx])
            err += e
            count += c
    seen = count > 0
    return float((err[seen] / count[seen]).mean())


def _predict(model, head, tokenizer, smiles: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    head.eval()
    out = []
    with torch.no_grad():
        for idx in batches(len(smiles), batch_size, None):
            out.append(_forward(model, head, tokenizer, smiles, idx).float().cpu().numpy())
    return np.concatenate(out)


class ChemBERTaBackend(Backend):
    results_dir = RESULTS_DIR / "chemberta"
    requires_datasets = True
    defaults = {"epochs": 30}

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--learning-rate", nargs="+", type=float, default=[3e-5], help="One or more encoder learning rates; each is swept like a seed (default: 3e-5)"
        )
        parser.add_argument("--head-lr-mult", type=float, default=10.0, help="Head learning rate as a multiple of the encoder's (default: 10)")
        parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01)")
        parser.add_argument("--batch-size", type=int, default=64, help="Molecules per batch (default: 64)")
        parser.add_argument("--patience", type=int, default=5, help="Stop after this many epochs without a better holdout MAE (default: 5)")
        parser.add_argument("--holdout-frac", type=float, default=0.1, help="Fraction of the training molecules held out for early stopping (default: 0.1)")
        parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")

    def validate(self, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
        if not 0 < args.holdout_frac < 1:
            parser.error(f"--holdout-frac must be in (0, 1), got {args.holdout_frac}")
        if args.patience < 1:
            parser.error(f"--patience must be at least 1, got {args.patience}")

    def run(self, args: argparse.Namespace, extra_args: list[str]) -> int:
        try:
            specs = parse_dataset_specs(args.datasets or [], with_challenge=False)
        except ValueError as exc:
            args.parser.error(str(exc))
        set_seed(args.seed)

        train_df, val_df, target_columns, eval_map = prepare_joint_split(specs, args, args.parser)

        holdout = split_holdout(train_df, args.holdout_frac, args.seed)
        fit_df, hold_df = train_df[~holdout], train_df[holdout]
        if hold_df[target_columns].notna().sum().sum() == 0:
            raise ValueError("The holdout has no labels on the selected heads; raise --holdout-frac")

        y_fit = fit_df[target_columns].to_numpy(dtype=np.float64)
        labelled = np.isfinite(y_fit)
        count = labelled.sum(axis=0)
        mean = np.where(count > 0, np.where(labelled, y_fit, 0.0).sum(axis=0) / np.maximum(count, 1), 0.0)
        var = np.where(labelled, (y_fit - mean) ** 2, 0.0).sum(axis=0) / np.maximum(count, 1)
        std = np.where(var > 1e-12, np.sqrt(var), 1.0)

        def standardized(frame: pd.DataFrame) -> torch.Tensor:
            return torch.tensor((frame[target_columns].to_numpy(dtype=np.float64) - mean) / std, dtype=torch.float32)

        fit_smiles, hold_smiles = fit_df["SMILES"].to_numpy(), hold_df["SMILES"].to_numpy()
        y_fit_t, y_hold_t = standardized(fit_df), standardized(hold_df)

        use_cuda = torch.cuda.is_available() and not args.cpu
        if use_cuda:
            check_cuda()

        base_dir = args.output_dir or RESULTS_DIR / "chemberta" / args.run_label
        output_dir = base_dir / f"lr_{args.learning_rate}_seed_{args.seed}"
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Datasets: {', '.join(args.datasets or []) or 'none'}")
        print(f"Heads: {len(target_columns)} ({len(eval_map)} scored)")
        print(f"Fit molecules: {len(fit_df)}, holdout molecules: {len(hold_df)}")
        print(f"Challenge validation molecules (scored only): {len(val_df)}")
        # --init continues from an encoder.pt a previous run wrote; otherwise the pretrained checkpoint.
        start_from = resolve_init(args, args.parser)
        print(f"Encoder: {start_from or MODEL_ID}, learning rate {args.learning_rate}, head x{args.head_lr_mult}, seed {args.seed}")
        print(f"Device: {'CUDA' if use_cuda else 'CPU'}")

        model = load_encoder(Path(start_from) if start_from else None)
        model = model.to("cuda" if use_cuda else "cpu")
        tokenizer = load_tokenizer()
        width = model.config.hidden_size
        head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, len(target_columns))).to(model.device)
        optimizer = torch.optim.AdamW(
            [
                {"params": list(model.parameters()), "lr": args.learning_rate},
                {"params": list(head.parameters()), "lr": args.learning_rate * args.head_lr_mult},
            ],
            weight_decay=args.weight_decay,
        )

        best_mae, best_epoch, best_state, wait = float("inf"), 0, snapshot(model, head), 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            head.train()
            total, seen = 0.0, 0
            for idx in tqdm(list(batches(len(fit_smiles), args.batch_size, np.random.default_rng(args.seed * 1000 + epoch))), desc=f"Epoch {epoch}", unit="batch", leave=False):
                pred = _forward(model, head, tokenizer, fit_smiles, idx).float()
                err, n = masked_abs_error(pred, y_fit_t[idx].to(pred.device))
                if n.sum() == 0:
                    continue
                loss = err.sum() / n.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], _CLIP_NORM)
                optimizer.step()
                total, seen = total + float(loss) * int(n.sum()), seen + int(n.sum())
            mae = _holdout_mae(model, head, tokenizer, hold_smiles, y_hold_t, args.batch_size * 2)
            improved = mae < best_mae
            print(f"Epoch {epoch}/{args.epochs} train_mae {total / max(seen, 1):.4f} holdout_mae {mae:.4f}{' *' if improved else ''}")
            if improved:
                best_mae, best_epoch, best_state, wait = mae, epoch, snapshot(model, head), 0
            else:
                wait += 1
                if wait >= args.patience:
                    print(f"Early stopping at epoch {epoch}; best epoch {best_epoch} (holdout_mae {best_mae:.4f})")
                    break

        model.load_state_dict(best_state[0])
        head.load_state_dict(best_state[1])

        val_pred = _predict(model, head, tokenizer, val_df["SMILES"].to_numpy(), args.batch_size * 2) * std + mean
        if not np.isfinite(val_pred).all():
            raise RuntimeError("Non-finite predictions returned by ChemBERTa-2.")

        self._save(model, head, output_dir, target_columns, mean, std, args, start_from)
        write_val_outputs(
            output_dir,
            f"chemberta_{args.run_label}_lr{args.learning_rate}_seed{args.seed}",
            val_df,
            fit_df,
            dict(zip(target_columns, val_pred.T)),
            eval_map,
            {"learning_rate": args.learning_rate, "seed": args.seed, "best_epoch": best_epoch, "holdout_mae": best_mae, "encoder": start_from or MODEL_ID},
        )
        return 0

    @staticmethod
    def _save(model, head, output_dir, target_columns, mean, std, args, start_from) -> None:
        """Write encoder.pt (loadable as the `chemberta[path]` input) and head.pt, then check the encoder reloads."""
        from selenocysteine.representations.chemberta import load_encoder as reload

        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        encoder_path = output_dir / "encoder.pt"
        # The architecture comes from the hub id, so a run started from another run's encoder keeps that id.
        base_model = MODEL_ID
        if start_from:
            previous = torch.load(Path(start_from), map_location="cpu", weights_only=False)
            base_model = previous.get("base_model") or MODEL_ID
        torch.save({"encoder": state, "base_model": base_model}, encoder_path)
        torch.save(
            {
                "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "target_columns": target_columns,
                "y_mean": mean,
                "y_std": std,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
            },
            output_dir / "head.pt",
        )
        # Fail now, not when the weights are first used as an input, if the saved format doesn't round-trip.
        reloaded = reload(encoder_path).state_dict()
        if reloaded.keys() != state.keys() or any(not torch.allclose(state[k].float(), reloaded[k].float().cpu()) for k in state):
            raise RuntimeError(f"{encoder_path} does not reload to the trained encoder")
