# -*- coding: UTF-8 -*-
"""End-to-end protocol checks for train_gpu.py without the real dataset."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_gpu  # noqa: E402
from split_manifest import build_split_indices  # noqa: E402


class CountingDataset(Dataset):
    def __init__(self, n_classes: int = 15, per_class: int = 5, length: int = 16):
        self.labels = [c for c in range(n_classes) for _ in range(per_class)]
        self.length = length
        self.access: Counter[int] = Counter()
        self.counts = [per_class] * n_classes
        self.meta = [(f"class_{c}.mat", per_class) for c in range(n_classes)]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        self.access[int(index)] += 1
        generator = torch.Generator().manual_seed(index)
        return {
            "data": torch.randn(self.length, generator=generator),
            "label": self.labels[index],
        }


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(1, 15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0] // train_gpu.TimeStep
        pooled = x.view(
            train_gpu.TimeStep, batch_size, x.shape[1]
        ).mean(dim=2).mean(dim=0)
        return self.fc(pooled.unsqueeze(1))


def make_args(root: str) -> argparse.Namespace:
    return argparse.Namespace(
        data=os.path.join(root, "unused.txt"),
        epochs=1,
        bs=8,
        lr=0.01,
        seed=0,
        tag="protocol_test",
        test_snr=[20.0],
        train_snr=None,
        workers=0,
        n_draw=2,
        val_draws=1,
        save_every=1,
        eval_every=1,
        selection="clean",
        variant="",
        report="best",
        val_fraction=0.15,
        test_fraction=0.30,
        splits_dir=os.path.join(root, "splits"),
        results_dir=os.path.join(root, "results"),
        models_dir=os.path.join(root, "models"),
        logs_dir=os.path.join(root, "logs"),
        predictions_dir=None,
        samples_per_file=5,
        resume=False,
        deterministic=True,
    )


class TrainProtocolTest(unittest.TestCase):
    def test_resume_rejects_protocol_or_split_change(self):
        valid = {
            "protocol": train_gpu.PROTOCOL_ID,
            "split_id": "split-a",
        }
        train_gpu.validate_resume_checkpoint(valid, "split-a")
        with self.assertRaisesRegex(RuntimeError, "different protocol"):
            train_gpu.validate_resume_checkpoint(
                {"protocol": "legacy", "split_id": "split-a"}, "split-a"
            )
        with self.assertRaisesRegex(RuntimeError, "different split"):
            train_gpu.validate_resume_checkpoint(valid, "split-b")

    def test_test_split_is_untouched_until_final_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for class_id in range(15):
                path = os.path.join(tmp, f"class_{class_id}.mat")
                with open(path, "wb") as fh:
                    fh.write(bytes([class_id]))
                files.append(path)

            dataset = CountingDataset()
            expected_test = set(
                build_split_indices(dataset.labels, seed=0, val_fraction=0.15,
                                    test_fraction=0.30)["test"]
            )
            self.assertTrue(expected_test)

            original_prepare = train_gpu.prepare_splits
            original_save = train_gpu.save_test_predictions
            observed = {"entered": False, "before": None}

            def prepare_and_reset(*args, **kwargs):
                bundle = original_prepare(*args, **kwargs)
                dataset.access.clear()
                return bundle

            def assert_no_test_access(*args, **kwargs):
                observed["entered"] = True
                observed["before"] = sum(dataset.access[i] for i in expected_test)
                self.assertEqual(observed["before"], 0)
                return original_save(*args, **kwargs)

            train_gpu.prepare_splits = prepare_and_reset
            train_gpu.save_test_predictions = assert_no_test_access
            try:
                result = train_gpu.run_experiment(
                    make_args(tmp),
                    dataset=dataset,
                    dataset_files=files,
                    model_factory=TinyNet,
                )
            finally:
                train_gpu.prepare_splits = original_prepare
                train_gpu.save_test_predictions = original_save

            self.assertTrue(observed["entered"])
            self.assertEqual(observed["before"], 0)
            self.assertGreater(
                sum(dataset.access[i] for i in expected_test), 0
            )
            self.assertEqual(result["protocol"], train_gpu.PROTOCOL_ID)
            self.assertEqual(result["trained_epochs"], 1)
            self.assertTrue(result["test_evaluated_after_selection"])
            self.assertTrue(os.path.isfile(result["prediction_file"]))

            with np.load(result["prediction_file"], allow_pickle=False) as payload:
                self.assertIn("y_true", payload)
                self.assertIn("clean_pred", payload)
                self.assertIn("snr20_pred", payload)
                self.assertEqual(payload["snr20_pred"].shape[0], 2)
                self.assertEqual(
                    payload["y_true"].shape[0], result["n_test"]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
