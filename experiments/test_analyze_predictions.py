# -*- coding: UTF-8 -*-
"""Tests for the protocol-v2 prediction audit on synthetic NPZ fixtures."""
from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

import numpy as np

from analyze_predictions import (
    PROTOCOL_ID,
    ProtocolViolation,
    check_coverage,
    error_structure,
    load_all,
    load_prediction,
    main,
    verify_splits,
)


N_CLASSES = 15
PER_CLASS = 20
TEST_PER_CLASS = 6


def class_offsets() -> list[int]:
    return [index * PER_CLASS for index in range(N_CLASSES)]


def fixture_labels() -> np.ndarray:
    labels = []
    for class_index in range(N_CLASSES):
        for local in range(PER_CLASS - TEST_PER_CLASS, PER_CLASS):
            labels.append(class_index)
    return np.asarray(labels, dtype=np.int64)


def build_splits(root: str, seeds: tuple[int, ...] = (0,)) -> tuple[str, dict[int, str]]:
    splits_dir = os.path.join(root, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    index_path = os.path.join(splits_dir, "manifest_index.csv")
    split_ids: dict[int, str] = {}
    with open(index_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "split_id", "dataset_signature", "manifest",
                         "n_train", "n_val", "n_test"])
        for seed in seeds:
            split_id = f"split{seed:04d}"
            split_ids[seed] = split_id
            indices = {"train": [], "val": [], "test": []}
            class_counts = []
            for class_index in range(N_CLASSES):
                offsets = class_offsets()[class_index]
                indices["train"].extend(
                    offsets + local for local in range(PER_CLASS - TEST_PER_CLASS - 3)
                )
                indices["val"].extend(
                    offsets + local
                    for local in range(PER_CLASS - TEST_PER_CLASS - 3,
                                       PER_CLASS - TEST_PER_CLASS)
                )
                indices["test"].extend(
                    offsets + local
                    for local in range(PER_CLASS - TEST_PER_CLASS, PER_CLASS)
                )
                class_counts.append({
                    "class_index": class_index,
                    "file": f"class_{class_index}.mat",
                    "n_total": PER_CLASS,
                    "n_train": PER_CLASS - TEST_PER_CLASS - 3,
                    "n_val": 3,
                    "n_test": TEST_PER_CLASS,
                })
            manifest = {
                "schema_version": 2,
                "protocol": "stratified-per-class_train_val_test",
                "seed": seed,
                "ratios": {"train": 0.55, "val": 0.15, "test": 0.30},
                "dataset_signature": "synthetic",
                "counts": {key: len(value) for key, value in indices.items()},
                "class_counts": class_counts,
                "indices": indices,
                "split_id": split_id,
                "selection_policy": "validation only",
            }
            manifest_path = os.path.join(splits_dir, f"synthetic_seed{seed}.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            writer.writerow([seed, split_id, "synthetic", manifest_path,
                             len(indices["train"]), len(indices["val"]),
                             len(indices["test"])])
    return splits_dir, split_ids


def logits_from_predictions(predictions: np.ndarray, n_classes: int = N_CLASSES):
    logits = np.zeros((predictions.size, n_classes), dtype=np.float32)
    logits[np.arange(predictions.size), predictions] = 10.0
    return logits


def write_npz(path: str, tag: str, seed: int, split_id: str,
              y_true: np.ndarray, clean_pred: np.ndarray,
              noisy: dict[str, np.ndarray] | None = None,
              protocol: str = PROTOCOL_ID) -> None:
    payload = {
        "y_true": y_true,
        "clean_logits": logits_from_predictions(clean_pred),
        "clean_pred": clean_pred.astype(np.int64),
        "protocol": np.asarray(protocol),
        "split_id": np.asarray(split_id),
        "tag": np.asarray(tag),
        "seed": np.asarray(seed, dtype=np.int64),
        "clean_accuracy": np.asarray(float((clean_pred == y_true).mean())),
    }
    for label, draws in (noisy or {}).items():
        draws = np.asarray(draws, dtype=np.int64)
        payload[f"{label}_logits"] = np.stack(
            [logits_from_predictions(row) for row in draws]
        ).astype(np.float32)
        payload[f"{label}_pred"] = draws.astype(np.int64)
        per_draw = (draws == y_true[None, :]).mean(axis=1)
        payload[f"{label}_accuracy"] = np.asarray(float(per_draw.mean()))
        payload[f"{label}_accuracy_std"] = np.asarray(
            float(per_draw.std(ddof=1)) if per_draw.size > 1 else 0.0
        )
    np.savez_compressed(path, **payload)


class FixtureMixin:
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.predictions = os.path.join(self.root, "predictions")
        os.makedirs(self.predictions)
        self.splits_dir, self.split_ids = build_splits(self.root, (0, 1))
        self.split_id = self.split_ids[0]
        self.y_true = fixture_labels()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def add(self, tag: str, seed: int = 0, clean_pred: np.ndarray | None = None,
            noisy: dict[str, np.ndarray] | None = None, split_id: str | None = None,
            name: str | None = None, protocol: str = PROTOCOL_ID) -> str:
        path = os.path.join(self.predictions, name or f"{tag}_seed{seed}.npz")
        write_npz(
            path, tag, seed, split_id or self.split_ids[seed], self.y_true,
            self.y_true if clean_pred is None else clean_pred, noisy, protocol,
        )
        return path


class TestLoading(FixtureMixin, unittest.TestCase):
    def test_clean_prediction_round_trip(self) -> None:
        path = self.add("b2")
        record = load_prediction(path)
        self.assertEqual(record["tag"], "b2")
        self.assertEqual(record["seed"], 0)
        self.assertAlmostEqual(record["clean"]["accuracy"], 1.0)

    def test_legacy_protocol_is_rejected(self) -> None:
        path = self.add("b2", protocol="v12_legacy")
        with self.assertRaises(ProtocolViolation):
            load_prediction(path)

    def test_smoke_file_is_rejected(self) -> None:
        path = self.add("smoke_v2", name="smoke_v2_seed0.npz")
        with self.assertRaises(ProtocolViolation):
            load_prediction(path)

    def test_quarantine_directory_is_rejected(self) -> None:
        quarantine = os.path.join(self.root, "_quarantine_smoke")
        os.makedirs(quarantine)
        path = os.path.join(quarantine, "b2_seed0.npz")
        write_npz(path, "b2", 0, self.split_id, self.y_true, self.y_true)
        with self.assertRaises(ProtocolViolation):
            load_prediction(path)

    def test_tag_filename_mismatch_is_rejected(self) -> None:
        path = self.add("b2", name="other_seed0.npz")
        with self.assertRaises(ProtocolViolation):
            load_prediction(path)

    def test_missing_predictions_raise(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_all(self.predictions, None)
        with self.assertRaises(FileNotFoundError):
            main(["--predictions-dir", self.predictions,
                  "--splits-dir", self.splits_dir,
                  "--out-dir", os.path.join(self.root, "analysis"),
                  "--allow-partial"])

    def test_split_mismatch_across_tags_raise(self) -> None:
        self.add("b2")
        self.add("revin", split_id="deadbeef")
        with self.assertRaises(ProtocolViolation):
            load_all(self.predictions, None)

    def test_y_true_must_match_manifest(self) -> None:
        result = {"b2": {0: {
            "tag": "b2", "seed": 0, "split_id": self.split_id,
            "y_true": self.y_true[::-1].copy(),
        }}}
        with self.assertRaises(ProtocolViolation):
            verify_splits(result, self.splits_dir)

    def test_incomplete_formal_matrix_raises(self) -> None:
        self.add("b2")
        results = load_all(self.predictions, ["b2"])
        with self.assertRaises(ProtocolViolation):
            check_coverage(results, ["b2"])


class TestErrorStructure(unittest.TestCase):
    def test_adjacent_and_cross_family_counts(self) -> None:
        y_true = np.repeat(np.arange(N_CLASSES), TEST_PER_CLASS)
        pred = y_true.copy()
        pred[3 * TEST_PER_CLASS:3 * TEST_PER_CLASS + 3] = 4
        pred[12 * TEST_PER_CLASS:12 * TEST_PER_CLASS + 2] = 2
        from analyze_predictions import confusion_counts

        structure = error_structure(confusion_counts(y_true, pred))
        self.assertEqual(structure["errors"], 5)
        self.assertEqual(structure["adjacent_load_errors"], 3)
        self.assertEqual(structure["cross_fault_family_errors"], 2)
        self.assertEqual(structure["baseline_errors"], 0)
        self.assertAlmostEqual(structure["adjacent_load_share"], 3 / 5)
        recall = {row["class"]: row["recall"] for row in structure["per_class_recall"]}
        self.assertAlmostEqual(recall[3], 0.5)
        self.assertAlmostEqual(recall[12], 4 / 6)


class TestNoiseModes(FixtureMixin, unittest.TestCase):
    def test_draw_mode_matches_json_accuracy(self) -> None:
        self.add("b2", noisy={"snr20": np.stack([
            self.y_true,
            self.y_true,
            np.roll(self.y_true, 1),
        ])})
        results = load_all(self.predictions, None)
        record = results["b2"][0]
        spec = record["conditions"]["snr20"]
        per_draw = (spec["pred"] == self.y_true[None, :]).mean(axis=1)
        self.assertAlmostEqual(spec["accuracy"], float(per_draw.mean()))
        self.assertEqual(spec["logits"].ndim, 3)

    def test_main_writes_outputs_and_modes(self) -> None:
        clean_noisy = {"snr20": np.stack([self.y_true] * 3)}
        for seed in (0, 1):
            degraded = self.y_true.copy()
            for index in range(seed + 1):
                degraded[index] = (degraded[index] + 1) % N_CLASSES
            self.add("b2", seed=seed, noisy=clean_noisy)
            self.add("revin", seed=seed, clean_pred=degraded.copy(),
                     noisy={"snr20": np.stack([degraded] * 3)})
        out_dir = os.path.join(self.root, "analysis")
        main(["--predictions-dir", self.predictions,
              "--splits-dir", self.splits_dir,
              "--out-dir", out_dir,
              "--conditions", "clean", "snr20",
              "--noise-mode", "draw",
              "--reference", "b2",
              "--allow-partial"])
        with open(os.path.join(out_dir, "summary.json"), "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        self.assertEqual(summary["protocol"], PROTOCOL_ID)
        clean = summary["summaries"]["clean"]["b2"]
        self.assertAlmostEqual(clean["accuracy_mean"], 1.0)
        noisy_unit = summary["summaries"]["snr20"]["b2"]
        self.assertEqual(noisy_unit["runs"][0]["n_units"], self.y_true.size * 3)
        self.assertEqual(len(summary["paired"]), 2)
        for name in ("summary.csv", "summary.md", "per_class_recall.csv",
                     "confusion_matrix.npz"):
            self.assertTrue(os.path.isfile(os.path.join(out_dir, name)), name)

    def test_meanlogit_mode_uses_one_unit_per_segment(self) -> None:
        draws = np.stack([self.y_true, np.roll(self.y_true, 1), self.y_true])
        self.add("b2", noisy={"snr20": draws})
        out_dir = os.path.join(self.root, "analysis")
        main(["--predictions-dir", self.predictions,
              "--splits-dir", self.splits_dir,
              "--out-dir", out_dir,
              "--conditions", "snr20",
              "--noise-mode", "meanlogit",
              "--allow-partial"])
        with open(os.path.join(out_dir, "summary.json"), "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        run = summary["summaries"]["snr20"]["b2"]["runs"][0]
        self.assertEqual(run["n_units"], self.y_true.size)
        self.assertAlmostEqual(run["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
