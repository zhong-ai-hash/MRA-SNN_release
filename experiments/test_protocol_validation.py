# -*- coding: UTF-8 -*-
"""Regression tests for strict v2 result loading and paired statistics."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_protocol import (  # noqa: E402
    PROTOCOL_ID,
    ProtocolViolation,
    ci95,
    holm_adjust,
    load_results,
    paired_test,
)


def valid_row(tag: str, seed: int, split_id: str = "split-a") -> dict:
    return {
        "tag": tag,
        "seed": seed,
        "protocol": PROTOCOL_ID,
        "split_id": split_id,
        "test_evaluated_after_selection": True,
        "clean": 90.0 + seed,
        "snr20": 80.0 + seed,
    }


def write_row(directory: str, filename: str, payload: dict) -> str:
    path = os.path.join(directory, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return path


class ResultProtocolTest(unittest.TestCase):
    def test_accepts_valid_rows_and_common_split_per_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_row(tmp, "a0.json", valid_row("base", 0, "split-a"))
            write_row(tmp, "b0.json", valid_row("ablation", 0, "split-a"))
            write_row(tmp, "a1.json", valid_row("base", 1, "split-b"))
            write_row(tmp, "b1.json", valid_row("ablation", 1, "split-b"))
            loaded = load_results(tmp)
            self.assertEqual(sorted(loaded), ["ablation", "base"])
            self.assertEqual(sorted(loaded["base"]), [0, 1])

    def test_rejects_legacy_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = valid_row("base", 0)
            row["protocol"] = "legacy_test_selected"
            write_row(tmp, "old.json", row)
            with self.assertRaisesRegex(ProtocolViolation, "protocol="):
                load_results(tmp)

    def test_rejects_missing_split_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = valid_row("base", 0)
            del row["split_id"]
            write_row(tmp, "missing.json", row)
            with self.assertRaisesRegex(ProtocolViolation, "missing fields"):
                load_results(tmp)

    def test_rejects_mixed_splits_for_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_row(tmp, "base.json", valid_row("base", 0, "split-a"))
            write_row(tmp, "ablation.json", valid_row("ablation", 0, "split-b"))
            with self.assertRaisesRegex(ProtocolViolation, "split_id mismatch"):
                load_results(tmp)

    def test_rejects_duplicate_tag_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_row(tmp, "base_a.json", valid_row("base", 0, "split-a"))
            write_row(tmp, "base_b.json", valid_row("base", 0, "split-a"))
            with self.assertRaisesRegex(ProtocolViolation, "duplicate result"):
                load_results(tmp)

    def test_rejects_test_flag_not_true(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = valid_row("base", 0)
            row["test_evaluated_after_selection"] = False
            write_row(tmp, "bad.json", row)
            with self.assertRaisesRegex(ProtocolViolation, "post-selection"):
                load_results(tmp)


class StatisticsTest(unittest.TestCase):
    def test_n5_ci_uses_t_4_critical_value(self):
        values = [10.0, 11.0, 12.0, 13.0, 14.0]
        low, high = ci95(values)
        sd = math.sqrt(2.5)
        half = 2.7764451051977987 * sd / math.sqrt(5.0)
        self.assertAlmostEqual(low, 12.0 - half, places=10)
        self.assertAlmostEqual(high, 12.0 + half, places=10)

    def test_paired_n5_ci_uses_t_4_critical_value(self):
        left = [10.0, 11.0, 12.0, 13.0, 14.0]
        right = [11.0, 12.5, 13.0, 15.0, 15.5]
        row = paired_test(left, right)
        self.assertEqual(row["n"], 5)
        self.assertAlmostEqual(row["t_critical"], 2.7764451051977987, places=12)
        self.assertAlmostEqual(
            row["ci_low"],
            row["mean_delta"] - row["t_critical"] * row["sd_delta"] / math.sqrt(5.0),
            places=12,
        )

    def test_holm_adjust_is_monotone_and_capped(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03, 0.002])
        expected = [0.03, 0.06, 0.06, 0.008]
        for got, want in zip(adjusted, expected):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(holm_adjust([0.9, 0.95, 1.0]), [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
