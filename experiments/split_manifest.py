# -*- coding: UTF-8 -*-
"""Deterministic, auditable train/validation/test splits for MFPT-15C.

The previous protocol used the test set as the validation set.  This module
creates one immutable manifest per seed and materialises three disjoint
Subset objects from that manifest.  Every variant that shares a seed must also
share the same split_id.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch


SCHEMA_VERSION = 2
PROTOCOL = "stratified-per-class_train_val_test"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dataset_signature(files: Sequence[str], counts: Sequence[int]) -> str:
    records = []
    for path, count in zip(files, counts):
        records.append(
            {
                "basename": os.path.basename(path),
                "bytes": os.path.getsize(path),
                "segments": int(count),
            }
        )
    return _sha256_text(json.dumps(records, sort_keys=True, separators=(",", ":")))


def build_split_indices(
    labels: Sequence[int],
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.30,
) -> dict[str, list[int]]:
    """Stratify within each class and return sorted global dataset indices."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")

    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.ndim != 1 or labels_arr.size == 0:
        raise ValueError("labels must be a non-empty 1-D sequence")
    classes = np.unique(labels_arr)

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for class_id in classes:
        class_idx = np.flatnonzero(labels_arr == class_id)
        # Independent class streams avoid one class's ordering changing merely
        # because another class has a different sample count.
        rng = np.random.RandomState(int(seed) * 100003 + int(class_id))
        order = class_idx.copy()
        rng.shuffle(order)

        n_total = len(order)
        n_val = int(round(n_total * val_fraction))
        n_test = int(round(n_total * test_fraction))
        n_train = n_total - n_val - n_test
        if n_train <= 0:
            raise ValueError(
                f"class {class_id} has only {n_total} samples; split would leave "
                f"train={n_train}, val={n_val}, test={n_test}"
            )

        val.extend(order[:n_val].tolist())
        test.extend(order[n_val:n_val + n_test].tolist())
        train.extend(order[n_val + n_test:].tolist())

    out = {
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
    }
    combined = out["train"] + out["val"] + out["test"]
    if len(combined) != len(labels_arr) or len(set(combined)) != len(labels_arr):
        raise RuntimeError("split is not a disjoint and exhaustive partition")
    if set(combined) != set(range(len(labels_arr))):
        raise RuntimeError("split does not cover every dataset index exactly once")
    return out


def _split_id(seed: int, ratios: Mapping[str, float], signature: str,
              indices: Mapping[str, Sequence[int]]) -> str:
    payload = {
        "schema": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "seed": int(seed),
        "ratios": dict(ratios),
        "dataset_signature": signature,
        "indices": {k: list(v) for k, v in indices.items()},
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))[:20]


def build_manifest(
    labels: Sequence[int],
    files: Sequence[str],
    counts: Sequence[int],
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.30,
) -> dict[str, Any]:
    indices = build_split_indices(labels, seed, val_fraction, test_fraction)
    train_fraction = 1.0 - val_fraction - test_fraction
    ratios = {
        "train": round(train_fraction, 6),
        "val": round(val_fraction, 6),
        "test": round(test_fraction, 6),
    }
    signature = dataset_signature(files, counts)
    labels_arr = np.asarray(labels, dtype=int)

    classes = []
    for class_id in np.unique(labels_arr):
        class_mask = np.flatnonzero(labels_arr == class_id).tolist()
        classes.append(
            {
                "class_index": int(class_id),
                "file": os.path.basename(files[int(class_id)]),
                "n_total": len(class_mask),
                "n_train": sum(i in set(indices["train"]) for i in class_mask),
                "n_val": sum(i in set(indices["val"]) for i in class_mask),
                "n_test": sum(i in set(indices["test"]) for i in class_mask),
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "seed": int(seed),
        "ratios": ratios,
        "dataset_signature": signature,
        "counts": {k: len(v) for k, v in indices.items()},
        "class_counts": classes,
        "indices": indices,
        "split_id": _split_id(seed, ratios, signature, indices),
        "selection_policy": (
            "best checkpoint by validation accuracy under the training "
            "distribution; test is evaluated once after training"
        ),
    }
    return manifest


def _read_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_manifest(manifest: Mapping[str, Any], out_dir: str) -> str:
    """Write atomically, or verify an existing manifest with the same split_id."""
    os.makedirs(out_dir, exist_ok=True)
    signature_tag = str(manifest["dataset_signature"])[:8]
    path = os.path.join(
        out_dir,
        f"mfpt15c_seed{int(manifest['seed'])}_sig{signature_tag}_v2.json",
    )
    if os.path.isfile(path):
        existing = _read_json(path)
        if existing.get("split_id") != manifest["split_id"]:
            raise RuntimeError(
                f"existing split manifest has a different split_id: {path}; "
                "do not silently reuse results across incompatible splits"
            )
        return path

    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.replace(tmp, path)
    except OSError:
        # A concurrent worker may have won the race.  The content must match.
        if not os.path.isfile(path) or _read_json(path).get("split_id") != manifest["split_id"]:
            raise
        if os.path.isfile(tmp):
            os.remove(tmp)
    return path


def assert_manifest_compatible(
    manifest: Mapping[str, Any],
    labels: Sequence[int],
    files: Sequence[str],
    counts: Sequence[int],
) -> None:
    expected = dataset_signature(files, counts)
    if manifest.get("dataset_signature") != expected:
        raise RuntimeError("dataset signature differs from the split manifest")
    rebuilt = build_split_indices(
        labels,
        int(manifest["seed"]),
        float(manifest["ratios"]["val"]),
        float(manifest["ratios"]["test"]),
    )
    if rebuilt != manifest.get("indices"):
        raise RuntimeError("split manifest indices are not reproducible")


def materialize_subsets(
    dataset: torch.utils.data.Dataset,
    manifest: Mapping[str, Any],
) -> tuple[torch.utils.data.Subset, torch.utils.data.Subset, torch.utils.data.Subset]:
    idx = manifest["indices"]
    return (
        torch.utils.data.Subset(dataset, list(idx["train"])),
        torch.utils.data.Subset(dataset, list(idx["val"])),
        torch.utils.data.Subset(dataset, list(idx["test"])),
    )


@dataclass(frozen=True)
class SplitBundle:
    manifest: dict[str, Any]
    manifest_path: str
    train: torch.utils.data.Subset
    val: torch.utils.data.Subset
    test: torch.utils.data.Subset


def prepare_splits(
    dataset: torch.utils.data.Dataset,
    files: Sequence[str],
    counts: Sequence[int],
    seed: int,
    out_dir: str,
    val_fraction: float = 0.15,
    test_fraction: float = 0.30,
) -> SplitBundle:
    labels = [int(dataset[i]["label"]) for i in range(len(dataset))]
    manifest = build_manifest(labels, files, counts, seed, val_fraction, test_fraction)
    assert_manifest_compatible(manifest, labels, files, counts)
    path = ensure_manifest(manifest, out_dir)
    train, val, test = materialize_subsets(dataset, manifest)
    return SplitBundle(manifest, path, train, val, test)
