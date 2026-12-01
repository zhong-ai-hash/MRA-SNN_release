# -*- coding: UTF-8 -*-
"""MRA-SNN training with a leakage-free validation/test protocol.

Protocol v2:
  * per-class stratified 55/15/30 split (1155/315/630 for the full dataset)
  * checkpoint selection uses validation data only
  * test data are evaluated once, after training and checkpoint selection
  * each seed writes an immutable split manifest reused by every variant
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from networks import MRASNN, TimeStep
from split_manifest import SplitBundle, prepare_splits


PROTOCOL_ID = "v2_train_val_test"
EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_ROOT = os.path.dirname(EXPERIMENT_DIR)
DEFAULT_SPLITS_DIR = os.path.join(V2_ROOT, "splits")
DEFAULT_RESULTS_DIR = os.path.join(V2_ROOT, "results")
DEFAULT_MODELS_DIR = os.path.join(V2_ROOT, "models")
DEFAULT_LOGS_DIR = os.path.join(V2_ROOT, "logs")


class MFPT15CFromList(Dataset):
    """One class per MAT file; each class yields num_samples x 1024 segments."""

    def __init__(self, files: list[str], num_samples: int = 140, seg: int = 1024):
        self.data: list[torch.Tensor] = []
        self.label: list[int] = []
        self.meta: list[tuple[str, int]] = []
        for i, path in enumerate(files):
            arr = sio.loadmat(path)["bearing"]["gs"][0, 0]
            n = 0
            for j in range(num_samples):
                start, end = j * seg, (j + 1) * seg
                if end > arr.shape[0]:
                    break
                self.data.append(torch.tensor(arr[start:end, 0], dtype=torch.float32))
                self.label.append(i)
                n += 1
            self.meta.append((os.path.basename(path), n))

    @property
    def counts(self) -> list[int]:
        return [n for _, n in self.meta]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"data": self.data[idx], "label": self.label[idx]}


def add_noise(x: torch.Tensor, snr_db: float, gen: torch.Generator) -> torch.Tensor:
    """Add white Gaussian noise at a per-sample signal-to-noise ratio."""
    power = (x ** 2).mean()
    noise_power = power / (10 ** (snr_db / 10.0))
    return x + torch.randn(x.shape, generator=gen) * torch.sqrt(noise_power)


def repeat_time(x: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Repeat [B,L] TimeStep times into [T*B,L] on the target device."""
    batch_size, length = x.shape
    repeated = torch.zeros((TimeStep * batch_size, length), device=device)
    for t in range(TimeStep):
        repeated[t * batch_size:(t + 1) * batch_size] = x
    return repeated


@torch.no_grad()
def _accuracy_once(
    net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    snr_db: float | None = None,
    gen: torch.Generator | None = None,
) -> float:
    correct = total = 0
    for batch in loader:
        x = batch["data"].float()
        y = batch["label"]
        if snr_db is not None:
            if gen is None:
                raise ValueError("a generator is required when adding test noise")
            x = add_noise(x, snr_db, gen)
        x = x.to(device, non_blocking=True)
        logits = net(repeat_time(x, device))
        correct += (logits.argmax(1).cpu() == y).sum().item()
        total += x.shape[0]
    return correct / total


@torch.no_grad()
def evaluate(
    net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    snr_db: float | None = None,
    seed: int = 0,
    n_draw: int = 1,
) -> tuple[float, float]:
    net.eval()
    if snr_db is None:
        return float(_accuracy_once(net, loader, device)), 0.0
    accuracies = []
    for draw in range(n_draw):
        generator = torch.Generator().manual_seed(seed * 7919 + draw)
        accuracies.append(_accuracy_once(net, loader, device, snr_db, generator))
    values = np.asarray(accuracies, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if n_draw > 1 else 0.0


def _snr_key(snr: float) -> str:
    return f"snr{int(snr) if float(snr).is_integer() else snr}"


def _atomic_json_dump(payload: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _build_loaders(
    split: SplitBundle,
    batch_size: int,
    workers: int,
    device: torch.device | str,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    pin_memory = torch.device(device).type == "cuda"
    train = DataLoader(
        split.train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=False,
        pin_memory=pin_memory,
    )
    val = DataLoader(
        split.val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        drop_last=False,
        pin_memory=pin_memory,
    )
    test = DataLoader(
        split.test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        drop_last=False,
        pin_memory=pin_memory,
    )
    return train, val, test


def validate_resume_checkpoint(checkpoint: dict[str, Any], split_id: str) -> None:
    """Refuse to resume across protocol or split boundaries."""
    if checkpoint.get("protocol") != PROTOCOL_ID:
        raise RuntimeError("refusing to resume a checkpoint from a different protocol")
    if checkpoint.get("split_id") != split_id:
        raise RuntimeError(
            "refusing to resume a checkpoint generated from a different split"
        )


@torch.no_grad()
def predict(
    net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    snr_db: float | None = None,
    seed: int = 0,
    n_draw: int = 1,
) -> dict[str, Any]:
    """Return test labels and logits without selecting a checkpoint.

    A clean pass has logits of shape [N, C].  A noisy pass keeps every draw,
    giving [D, N, C], so later analyses can distinguish seed variance from
    noise-draw variance.
    """
    net.eval()
    draws = 1 if snr_db is None else max(1, int(n_draw))
    y_true: np.ndarray | None = None
    logits_draws: list[np.ndarray] = []
    accuracies: list[float] = []

    for draw in range(draws):
        generator = (
            None
            if snr_db is None
            else torch.Generator().manual_seed(int(seed) * 7919 + draw)
        )
        logits_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for batch in loader:
            x = batch["data"].float()
            y = batch["label"]
            if snr_db is not None:
                if generator is None:
                    raise RuntimeError("a generator is required for noisy prediction")
                x = add_noise(x, snr_db, generator)
            x = x.to(device, non_blocking=True)
            logits = net(repeat_time(x, device))
            logits_parts.append(logits.detach().cpu().numpy())
            y_parts.append(y.numpy())
        logits_np = np.concatenate(logits_parts, axis=0)
        y_np = np.concatenate(y_parts, axis=0)
        if y_true is None:
            y_true = y_np
        elif not np.array_equal(y_true, y_np):
            raise RuntimeError("loader order changed between prediction draws")
        logits_draws.append(logits_np)
        accuracies.append(float((logits_np.argmax(axis=1) == y_np).mean()))

    if y_true is None:
        raise RuntimeError("cannot predict on an empty loader")
    logits_array = (
        logits_draws[0]
        if snr_db is None
        else np.stack(logits_draws, axis=0)
    )
    pred_array = logits_array.argmax(axis=-1)
    values = np.asarray(accuracies, dtype=float)
    return {
        "y_true": y_true.astype(np.int64, copy=False),
        "logits": logits_array.astype(np.float32, copy=False),
        "pred": pred_array.astype(np.int64, copy=False),
        "accuracy": float(values.mean()),
        "accuracy_std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "n_draw": int(draws),
        "snr_db": snr_db,
    }


def _atomic_npz_dump(payload: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def save_test_predictions(
    net: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device | str,
    out_dir: str,
    tag: str,
    seed: int,
    split_id: str,
    snr_levels: list[float],
    n_draw: int = 5,
) -> tuple[dict[str, float], str]:
    """Evaluate clean and noisy test conditions after checkpoint selection."""
    clean = predict(net, test_loader, device)
    payload: dict[str, Any] = {
        "y_true": clean["y_true"],
        "clean_logits": clean["logits"],
        "clean_pred": clean["pred"],
        "protocol": np.asarray(PROTOCOL_ID),
        "split_id": np.asarray(split_id),
        "tag": np.asarray(tag),
        "seed": np.asarray(seed, dtype=np.int64),
        "clean_accuracy": np.asarray(clean["accuracy"], dtype=np.float64),
        "snr_levels": np.asarray(snr_levels, dtype=np.float64),
    }
    metrics = {"clean": float(clean["accuracy"])}
    for snr in snr_levels:
        result = predict(
            net,
            test_loader,
            device,
            snr_db=float(snr),
            seed=seed,
            n_draw=n_draw,
        )
        key = _snr_key(float(snr))
        payload[f"{key}_logits"] = result["logits"]
        payload[f"{key}_pred"] = result["pred"]
        payload[f"{key}_accuracy"] = np.asarray(result["accuracy"], dtype=np.float64)
        payload[f"{key}_accuracy_std"] = np.asarray(
            result["accuracy_std"], dtype=np.float64
        )
        metrics[key] = float(result["accuracy"])
        metrics[f"{key}_std"] = float(result["accuracy_std"])

    path = os.path.join(out_dir, f"{tag}_seed{seed}.npz")
    _atomic_npz_dump(payload, path)
    return metrics, path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=os.path.join(EXPERIMENT_DIR, "mfpt15c", "files_list.txt"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--test-snr", type=float, nargs="+", default=None)
    parser.add_argument("--train-snr", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-draw", type=int, default=5)
    parser.add_argument("--val-draws", type=int, default=3,
                        help="noise draws per validation check when selecting on noisy validation")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=1,
                        help="validation interval; the test set is never used here")
    parser.add_argument(
        "--selection",
        choices=["train-distribution", "clean"],
        default="train-distribution",
        help="validation distribution used to choose the checkpoint",
    )
    parser.add_argument("--variant", default="")
    parser.add_argument(
        "--report",
        choices=["last", "best"],
        default="best",
        help="report the last checkpoint or the validation-best checkpoint",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.30)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--logs-dir", default=DEFAULT_LOGS_DIR)
    parser.add_argument(
        "--predictions-dir",
        default=None,
        help="defaults to <results-dir>/predictions",
    )
    parser.add_argument(
        "--samples-per-file",
        type=int,
        default=140,
        help="smoke tests only; the paper protocol requires 140",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--deterministic", action="store_true", default=True)
    return parser.parse_args()


def run_experiment(
    args: argparse.Namespace,
    dataset: Dataset | None = None,
    dataset_files: list[str] | None = None,
    model_factory: Any | None = None,
) -> dict[str, Any]:
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.samples_per_file < 3:
        raise ValueError("--samples-per-file must leave room for three splits")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} protocol={PROTOCOL_ID} seed={args.seed} "
        f"epochs={args.epochs} tag={args.tag}"
    )
    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)} "
            f"mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB"
        )

    if dataset is None:
        with open(args.data, encoding="utf-8") as fh:
            files = [line.strip() for line in fh if line.strip()]
        base = os.path.dirname(os.path.abspath(args.data))
        files = [
            path if os.path.isabs(path) else os.path.join(base, path)
            for path in files
        ]
        missing = [path for path in files if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} data files not found, e.g. {missing[0]}"
            )
        if not files:
            raise ValueError("empty data file list")
        dataset = MFPT15CFromList(files, num_samples=args.samples_per_file)
    else:
        if dataset_files is None:
            raise ValueError("dataset_files is required when a dataset is injected")
        files = list(dataset_files)
    for name, count in getattr(dataset, "meta", []):
        if count != args.samples_per_file:
            print(f"  [warning] {name}: only {count} segments available")
    print(f"data: {len(files)} classes, {len(dataset)} segments")

    split = prepare_splits(
        dataset,
        files,
        dataset.counts,
        args.seed,
        args.splits_dir,
        args.val_fraction,
        args.test_fraction,
    )
    manifest = split.manifest
    print(
        f"split_id={manifest['split_id']} "
        f"train/val/test={manifest['counts']['train']}/"
        f"{manifest['counts']['val']}/{manifest['counts']['test']}"
    )
    print(f"split manifest: {split.manifest_path}")

    train_loader, val_loader, test_loader = _build_loaders(
        split, args.bs, args.workers, device
    )

    if model_factory is not None:
        net = model_factory().to(device)
    elif args.variant:
        from variants import build

        net = build(args.variant).to(device)
    else:
        net = MRASNN().to(device)
    total_params = sum(parameter.numel() for parameter in net.parameters())
    print(f"variant={args.variant or 'base'} params={total_params:,}")

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 30, 0.1)

    for directory in (args.models_dir, args.results_dir, args.logs_dir):
        os.makedirs(directory, exist_ok=True)
    checkpoint_path = os.path.join(
        args.models_dir, f"{args.tag}_seed{args.seed}_v2.pth"
    )

    selection_snr = args.train_snr if args.selection == "train-distribution" else None
    selection_metric = (
        f"val_{_snr_key(selection_snr)}_acc"
        if selection_snr is not None
        else "val_clean_acc"
    )

    start_epoch = 0
    best_val = -float("inf")
    best_val_clean = float("nan")
    best_epoch = 0
    best_train_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    if args.resume and os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        validate_resume_checkpoint(checkpoint, manifest["split_id"])
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        scheduler.load_state_dict(checkpoint["sched"])
        start_epoch = int(checkpoint["epoch"])
        best_val = float(checkpoint.get("best_val", -float("inf")))
        best_val_clean = float(checkpoint.get("best_val_clean", float("nan")))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        best_train_acc = float(checkpoint.get("best_train_acc", 0.0))
        best_state = checkpoint.get("best_model")
        history = list(checkpoint.get("history", []))
        print(
            f"[resume] epoch={start_epoch} best_val={best_val:.4f} "
            f"best_epoch={best_epoch}"
        )

    started = time.time()
    epoch_times: list[float] = []
    last_epoch = start_epoch
    for epoch in range(start_epoch + 1, args.epochs + 1):
        last_epoch = epoch
        net.train()
        epoch_started = time.time()
        train_generator = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        running_loss = train_correct = seen = 0

        for batch in train_loader:
            x = batch["data"].float()
            y = batch["label"].to(device, non_blocking=True)
            if args.train_snr is not None:
                x = add_noise(x, args.train_snr, train_generator)
            x = x.to(device, non_blocking=True)
            logits = net(repeat_time(x, device))
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.shape[0]
            train_correct += (logits.argmax(1) == y).sum().item()
            seen += x.shape[0]
        scheduler.step()
        epoch_times.append(time.time() - epoch_started)

        if epoch % args.eval_every == 0 or epoch == 1 or epoch == args.epochs:
            val_select, val_select_std = evaluate(
                net,
                val_loader,
                device,
                snr_db=selection_snr,
                seed=args.seed * 10000 + epoch,
                n_draw=args.val_draws if selection_snr is not None else 1,
            )
            if selection_snr is None:
                val_clean, val_clean_std = val_select, 0.0
            else:
                val_clean, val_clean_std = evaluate(net, val_loader, device)

            record = {
                "epoch": epoch,
                "train_loss": running_loss / seen,
                "train_acc": train_correct / seen * 100.0,
                "val_select": val_select * 100.0,
                "val_select_std": val_select_std * 100.0,
                "val_clean": val_clean * 100.0,
                "val_clean_std": val_clean_std * 100.0,
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            elapsed_min = (time.time() - started) / 60.0
            eta_min = np.mean(epoch_times[-5:]) * (args.epochs - epoch) / 60.0
            print(
                f"[{epoch:3d}/{args.epochs}] loss={record['train_loss']:.4f} "
                f"train={record['train_acc']:.2f}% "
                f"{selection_metric}={val_select * 100.0:.2f}% "
                f"val_clean={val_clean * 100.0:.2f}% | "
                f"{elapsed_min:.1f}min elapsed, ~{eta_min:.0f}min left"
            )

            if val_select > best_val:
                best_val = val_select
                best_val_clean = val_clean
                best_epoch = epoch
                best_train_acc = record["train_acc"]
                best_state = {
                    key: value.detach().clone()
                    for key, value in net.state_dict().items()
                }

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(
                {
                    "protocol": PROTOCOL_ID,
                    "model": net.state_dict(),
                    "opt": optimizer.state_dict(),
                    "sched": scheduler.state_dict(),
                    "epoch": epoch,
                    "trained_epochs": epoch,
                    "best_val": best_val,
                    "best_val_clean": best_val_clean,
                    "best_epoch": best_epoch,
                    "best_train_acc": best_train_acc,
                    "best_model": best_state,
                    "history": history,
                    "split_id": manifest["split_id"],
                },
                checkpoint_path,
            )

    if args.report == "best":
        if best_state is None:
            raise RuntimeError("no validation-best checkpoint was recorded")
        net.load_state_dict(best_state)
        print(f"[report=best] epoch={best_epoch} validation={best_val * 100.0:.2f}%")
    else:
        print("[report=last] using the final epoch checkpoint")

    # This is the first and only use of test data for model evaluation.
    final_val_select, _ = evaluate(
        net,
        val_loader,
        device,
        snr_db=selection_snr,
        seed=args.seed * 10000 + 9999,
        n_draw=args.val_draws if selection_snr is not None else 1,
    )
    final_val_clean, _ = evaluate(net, val_loader, device)
    predictions_dir = getattr(args, "predictions_dir", None) or os.path.join(
        args.results_dir, "predictions"
    )
    request_snrs = [float(value) for value in (args.test_snr or [])]
    test_metrics, prediction_path = save_test_predictions(
        net,
        test_loader,
        device,
        predictions_dir,
        args.tag,
        args.seed,
        manifest["split_id"],
        request_snrs,
        n_draw=args.n_draw,
    )
    test_clean = float(test_metrics["clean"])

    result: dict[str, Any] = {
        "tag": args.tag,
        "seed": args.seed,
        "epochs": args.epochs,
        "trained_epochs": last_epoch,
        "params": total_params,
        "variant": args.variant or "base",
        "protocol": PROTOCOL_ID,
        "split_id": manifest["split_id"],
        "split_manifest": split.manifest_path,
        "split_protocol": manifest["protocol"],
        "split_ratios": manifest["ratios"],
        "n_train": manifest["counts"]["train"],
        "n_val": manifest["counts"]["val"],
        "n_test": manifest["counts"]["test"],
        "selection_metric": selection_metric,
        "selection_snr": selection_snr,
        "selection_policy": manifest["selection_policy"],
        "report": args.report,
        "best_epoch": best_epoch,
        "best_val": round(best_val * 100.0, 4),
        "best_val_clean": (
            round(best_val_clean * 100.0, 4)
            if np.isfinite(best_val_clean) else None
        ),
        "best_train_acc": round(best_train_acc, 4),
        "final_val_select": round(final_val_select * 100.0, 4),
        "final_val_clean": round(final_val_clean * 100.0, 4),
        "test_clean": round(test_clean * 100.0, 4),
        "clean": round(test_clean * 100.0, 4),
        "prediction_file": prediction_path,
        "secs": round(time.time() - started, 1),
        "secs_per_epoch": (
            round(float(np.mean(epoch_times)), 2) if epoch_times else 0.0
        ),
        "train_snr": args.train_snr,
        "device": str(device),
        "batch_size": args.bs,
        "samples_per_file": args.samples_per_file,
        "test_evaluated_after_selection": True,
        "val_history": history,
    }
    for snr in request_snrs:
        key = _snr_key(snr)
        mean = float(test_metrics[key])
        std = float(test_metrics[f"{key}_std"])
        result[f"test_{key}"] = round(mean * 100.0, 4)
        result[f"test_{key}_std"] = round(std * 100.0, 4)
        # Backwards-compatible aliases for plotting/stat scripts.
        result[key] = round(mean * 100.0, 4)
        result[f"{key}_std"] = round(std * 100.0, 4)

    print(json.dumps(
        {k: v for k, v in result.items() if k != "val_history"},
        ensure_ascii=False,
        indent=2,
    ))
    result_path = os.path.join(
        args.results_dir, f"{args.tag}_seed{args.seed}.json"
    )
    _atomic_json_dump(result, result_path)
    print(f"result: {result_path}")
    return result


def main() -> None:
    run_experiment(_parse_args())


if __name__ == "__main__":
    main()
