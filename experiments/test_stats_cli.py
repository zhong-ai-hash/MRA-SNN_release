# -*- coding: UTF-8 -*-
"""End-to-end smoke tests for aggregate.py, paired.py, and paper2_stats.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable


def write_rows(directory: str, legacy: bool = False) -> None:
    for seed in range(5):
        for tag, offset in (("b2", 0.0), ("g4_revin", 1.0 + 0.2 * seed)):
            row = {
                "tag": tag,
                "seed": seed,
                "variant": "base" if tag == "b2" else "revin",
                "protocol": "legacy_test_selected" if legacy else "v2_train_val_test",
                "split_id": f"split-{seed}",
                "test_evaluated_after_selection": True,
                "clean": 90.0 + offset + 0.1 * seed,
                "snr20": 80.0 + offset + 0.2 * seed,
                "params": 1000,
                "secs_per_epoch": 1.0,
            }
            path = os.path.join(directory, f"{tag}_seed{seed}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(row, fh)


def run_script(name: str, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [PYTHON, os.path.join(EXPERIMENT_DIR, name), *args],
        cwd=EXPERIMENT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )


class StatsCliTest(unittest.TestCase):
    def test_aggregate_paired_and_paper_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp)

            aggregate = run_script("aggregate.py", tmp, "--g2-tag", "b2")
            self.assertEqual(aggregate.returncode, 0, aggregate.stderr + aggregate.stdout)
            self.assertIn("split_id=split-0,split-1", aggregate.stdout)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "summary.md")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "summary.csv")))

            paired = run_script(
                "paired.py", tmp, "--a", "b2", "--b", "g4_revin",
                "--metrics", "clean", "snr20",
            )
            self.assertEqual(paired.returncode, 0, paired.stderr + paired.stdout)
            self.assertIn("p_Holm", paired.stdout)
            self.assertIn("clean", paired.stdout)
            self.assertIn("snr20", paired.stdout)

            out_path = os.path.join(tmp, "statistics.md")
            paper = run_script(
                "paper2_stats.py", "--results-dir", tmp, "--out", out_path
            )
            self.assertEqual(paper.returncode, 0, paper.stderr + paper.stdout)
            with open(out_path, encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("## Absolute accuracy", text)
            self.assertIn("p_Holm", text)
            self.assertIn("distinct split_ids: 5", text)

    def test_all_scripts_reject_legacy_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp, legacy=True)
            for name, args in (
                ("aggregate.py", (tmp,)),
                ("paired.py", (tmp, "--a", "b2", "--b", "g4_revin")),
                ("paper2_stats.py", ("--results-dir", tmp)),
            ):
                result = run_script(name, *args)
                self.assertEqual(result.returncode, 2, name)
                self.assertIn("拒绝", result.stdout, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
