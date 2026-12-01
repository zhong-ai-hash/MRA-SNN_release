# -*- coding: UTF-8 -*-
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from split_manifest import (
    assert_manifest_compatible,
    build_manifest,
    build_split_indices,
    ensure_manifest,
)


def synthetic_labels(n_classes=15, n_per_class=140):
    return [c for c in range(n_classes) for _ in range(n_per_class)]


def synthetic_files(n_classes=15):
    return [f"class_{c}.mat" for c in range(n_classes)]


class SplitProtocolTest(unittest.TestCase):
    def test_disjoint_exhaustive_and_expected_sizes(self):
        labels = synthetic_labels()
        split = build_split_indices(labels, seed=7, val_fraction=0.15, test_fraction=0.30)
        self.assertEqual({k: len(v) for k, v in split.items()},
                         {"train": 1155, "val": 315, "test": 630})
        combined = split["train"] + split["val"] + split["test"]
        self.assertEqual(len(combined), len(labels))
        self.assertEqual(len(set(combined)), len(labels))
        self.assertEqual(set(combined), set(range(len(labels))))

    def test_each_class_has_77_21_42(self):
        labels = synthetic_labels()
        split = build_split_indices(labels, seed=0)
        for c in range(15):
            members = {i for i, label in enumerate(labels) if label == c}
            self.assertEqual(len(members & set(split["train"])), 77)
            self.assertEqual(len(members & set(split["val"])), 21)
            self.assertEqual(len(members & set(split["test"])), 42)

    def test_same_seed_is_deterministic(self):
        labels = synthetic_labels()
        a = build_split_indices(labels, seed=3)
        b = build_split_indices(labels, seed=3)
        self.assertEqual(a, b)
        self.assertNotEqual(a, build_split_indices(labels, seed=4))

    def test_manifest_is_stable_and_verifiable(self):
        labels = synthetic_labels()
        files = synthetic_files()
        counts = [140] * 15
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            for name in files:
                path = os.path.join(tmp, name)
                with open(path, "wb") as fh:
                    fh.write(name.encode("utf-8"))
                records.append(path)
            manifest = build_manifest(labels, records, counts, seed=11)
            path_a = ensure_manifest(manifest, os.path.join(tmp, "splits"))
            path_b = ensure_manifest(manifest, os.path.join(tmp, "splits"))
            self.assertEqual(path_a, path_b)
            assert_manifest_compatible(manifest, labels, records, counts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
