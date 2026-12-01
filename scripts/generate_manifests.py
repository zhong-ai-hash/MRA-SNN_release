#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Generate and audit the eight formal MFPT-15C split manifests."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import scipy.io as sio


V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT_DIR = os.path.join(V2_ROOT, "experiments")
sys.path.insert(0, EXPERIMENT_DIR)

from split_manifest import (  # noqa: E402
    build_manifest,
    build_split_indices,
    dataset_signature,
    ensure_manifest,
)


DEFAULT_DATA_LIST = os.path.join(EXPERIMENT_DIR, "mfpt15c", "files_list.txt")
DEFAULT_OUT_DIR = os.path.join(V2_ROOT, "splits")
SEGMENT_LENGTH = 1024
SEGMENTS_PER_CLASS = 140
N_CLASSES = 15


def resolve_files(list_path: str) -> list[str]:
    base = os.path.dirname(os.path.abspath(list_path))
    with open(list_path, "r", encoding="utf-8") as fh:
        entries = [line.strip() for line in fh if line.strip()]
    paths = [
        entry if os.path.isabs(entry) else os.path.join(base, entry)
        for entry in entries
    ]
    if len(paths) != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES} files, found {len(paths)}")
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"missing data files: {missing}")
    return paths


def count_segments(path: str) -> int:
    signal = sio.loadmat(path)["bearing"]["gs"][0, 0]
    if signal.ndim != 2 or signal.shape[1] != 1:
        raise ValueError(f"unexpected signal shape in {path}: {signal.shape}")
    return min(SEGMENTS_PER_CLASS, signal.shape[0] // SEGMENT_LENGTH)


def audit_manifest(
    manifest: dict,
    files: list[str],
    counts: list[int],
    labels: list[int],
) -> None:
    if manifest["counts"] != {"train": 1155, "val": 315, "test": 630}:
        raise AssertionError(f"unexpected split counts: {manifest['counts']}")

    for row in manifest["class_counts"]:
        observed = (row["n_train"], row["n_val"], row["n_test"])
        if observed != (77, 21, 42):
            raise AssertionError(
                f"class {row['class_index']} has counts {observed}, expected 77/21/42"
            )

    idx = manifest["indices"]
    all_indices = idx["train"] + idx["val"] + idx["test"]
    if len(all_indices) != len(labels) or set(all_indices) != set(range(len(labels))):
        raise AssertionError("manifest is not a disjoint and exhaustive partition")

    rebuilt = build_split_indices(
        labels,
        seed=int(manifest["seed"]),
        val_fraction=float(manifest["ratios"]["val"]),
        test_fraction=float(manifest["ratios"]["test"]),
    )
    if rebuilt != idx:
        raise AssertionError("manifest indices are not reproducible")
    if manifest["dataset_signature"] != dataset_signature(files, counts):
        raise AssertionError("dataset signature does not match the source files")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-list", default=DEFAULT_DATA_LIST)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", default="0-7")
    args = parser.parse_args()

    if "-" in args.seeds:
        start, end = (int(value) for value in args.seeds.split("-", 1))
        seeds = list(range(start, end + 1))
    else:
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]

    files = resolve_files(args.data_list)
    counts = [count_segments(path) for path in files]
    if counts != [SEGMENTS_PER_CLASS] * N_CLASSES:
        raise ValueError(f"unexpected per-class segment counts: {counts}")

    labels = [class_id for class_id in range(N_CLASSES)
              for _ in range(SEGMENTS_PER_CLASS)]
    os.makedirs(args.out_dir, exist_ok=True)

    records = []
    split_ids: set[str] = set()
    for seed in seeds:
        manifest = build_manifest(
            labels,
            files,
            counts,
            seed=seed,
            val_fraction=0.15,
            test_fraction=0.30,
        )
        audit_manifest(manifest, files, counts, labels)
        if manifest["split_id"] in split_ids:
            raise AssertionError(f"duplicate split_id for seed {seed}")
        split_ids.add(manifest["split_id"])
        path = ensure_manifest(manifest, args.out_dir)
        records.append(
            {
                "seed": seed,
                "split_id": manifest["split_id"],
                "dataset_signature": manifest["dataset_signature"],
                # Store a portable name.  Consumers resolve it relative to
                # their own splits directory, so the cloud package works after
                # being copied to a different absolute path.
                "manifest": os.path.basename(path),
                "n_train": manifest["counts"]["train"],
                "n_val": manifest["counts"]["val"],
                "n_test": manifest["counts"]["test"],
            }
        )
        print(
            f"seed={seed} split_id={manifest['split_id']} "
            f"train/val/test={manifest['counts']['train']}/"
            f"{manifest['counts']['val']}/{manifest['counts']['test']} -> {path}"
        )

    dataset_signatures = {record["dataset_signature"] for record in records}
    if len(dataset_signatures) != 1:
        raise AssertionError("dataset signature differs across seeds")

    audit = {
        "protocol": "stratified-per-class_train_val_test",
        "segment_length": SEGMENT_LENGTH,
        "segments_per_class": SEGMENTS_PER_CLASS,
        "n_classes": N_CLASSES,
        "class_counts": dict(Counter(labels)),
        "per_class_split": {"train": 77, "val": 21, "test": 42},
        "total_split": {"train": 1155, "val": 315, "test": 630},
        "dataset_signature": records[0]["dataset_signature"],
        "n_distinct_split_ids": len(split_ids),
        "seeds": records,
    }
    audit_path = os.path.join(args.out_dir, "manifest_audit.json")
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())

    index_path = os.path.join(args.out_dir, "manifest_index.csv")
    with open(index_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"audit: {audit_path}")
    print(f"index: {index_path}")


if __name__ == "__main__":
    main()
