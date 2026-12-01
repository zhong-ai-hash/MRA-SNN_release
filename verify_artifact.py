#!/usr/bin/env python3
"""Verify the frozen 102-run reproducibility artifact.

The default mode uses only the Python standard library: it checks file counts,
schemas, split definitions, run/prediction pairing, and SHA-256 digests.

``--deep`` additionally requires NumPy and SciPy. It recomputes every reported
accuracy from the released predictions and regenerates ``paper_tables.json``
from scratch, then compares the result with the released table.

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_RUNS = 102
EXPECTED_SPLITS = 8
N_TEST = 630
SPLIT_RATIOS = {"train": 0.55, "val": 0.15, "test": 0.3}
SPLIT_COUNTS = {"train": 1155, "val": 315, "test": 630}


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.notes: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failures.append(message)

    def ok(self, message: str) -> None:
        self.notes.append(message)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def npy_header(archive: zipfile.ZipFile, member: str) -> dict:
    with archive.open(member) as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError(f"{member}: not an NPY member")
        major, _minor = handle.read(2)
        if major == 1:
            header_len = struct.unpack("<H", handle.read(2))[0]
        else:
            header_len = struct.unpack("<I", handle.read(4))[0]
        return ast.literal_eval(handle.read(header_len).decode("latin1"))


def check_structure(report: Report) -> tuple[dict[str, dict], list[Path]]:
    runs_dir = ROOT / "results"
    pred_dir = runs_dir / "predictions"
    split_dir = ROOT / "splits"

    run_paths = sorted(p for p in runs_dir.glob("*_seed*.json"))
    pred_paths = sorted(pred_dir.glob("*.npz"))
    split_paths = sorted(split_dir.glob("mfpt15c_seed*_v2.json"))

    report.check(len(run_paths) == EXPECTED_RUNS,
                 f"expected {EXPECTED_RUNS} run JSON files, found {len(run_paths)}")
    report.check(len(pred_paths) == EXPECTED_RUNS,
                 f"expected {EXPECTED_RUNS} prediction files, found {len(pred_paths)}")
    report.check(len(split_paths) == EXPECTED_SPLITS,
                 f"expected {EXPECTED_SPLITS} split manifests, found {len(split_paths)}")

    records: dict[str, dict] = {}
    for path in run_paths:
        record = load_json(path)
        stem = path.stem
        report.check(isinstance(record, dict), f"{path.name}: not a JSON object")
        report.check(record.get("protocol") == "v2_train_val_test",
                     f"{path.name}: unexpected protocol {record.get('protocol')!r}")
        report.check(record.get("n_test") == N_TEST,
                     f"{path.name}: n_test is {record.get('n_test')!r}")
        report.check(record.get("split_ratios") == SPLIT_RATIOS,
                     f"{path.name}: split ratios do not match 55/15/30")
        report.check(f"{record.get('tag')}_seed{record.get('seed')}" == stem,
                     f"{path.name}: tag/seed do not reconstruct the filename")
        report.check(isinstance(record.get("seed"), int),
                     f"{path.name}: seed is not an integer")
        records[stem] = record

    pred_stems = {p.stem for p in pred_paths}
    report.check(set(records) == pred_stems,
                 "run records and prediction files do not pair one-to-one")

    for stem in sorted(set(records) & pred_stems):
        with zipfile.ZipFile(pred_dir / f"{stem}.npz") as archive:
            names = {member[:-4] for member in archive.namelist() if member.endswith(".npy")}
            required = {"y_true", "clean_pred", "clean_accuracy", "tag", "seed"}
            report.check(required <= names, f"{stem}.npz: missing {sorted(required - names)}")
            if "y_true" in names:
                shape = npy_header(archive, "y_true.npy")["shape"]
                report.check(shape == (N_TEST,), f"{stem}.npz: y_true shape {shape}")
            conditions = [name for name in ("snr30", "snr25", "snr20", "snr10", "snr0")
                          if f"{name}_pred" in names]
            report.check(bool(conditions), f"{stem}.npz: no noise condition arrays")
            for condition in conditions:
                shape = npy_header(archive, f"{condition}_pred.npy")["shape"]
                report.check(shape == (5, N_TEST),
                             f"{stem}.npz: {condition}_pred shape {shape}")

    for path in split_paths:
        manifest = load_json(path)
        report.check(manifest.get("ratios") == SPLIT_RATIOS,
                     f"{path.name}: ratios do not match 55/15/30")
        report.check(manifest.get("counts") == SPLIT_COUNTS,
                     f"{path.name}: counts do not match 1155/315/630")
        report.check(len(manifest.get("class_counts", [])) == 15,
                     f"{path.name}: expected 15 classes")
        report.check(all(item.get("n_total") == 140
                         for item in manifest.get("class_counts", [])),
                     f"{path.name}: expected 140 segments per class")

    seeds = sorted(load_json(path).get("seed") for path in split_paths)
    report.check(seeds == list(range(EXPECTED_SPLITS)),
                 f"split seeds are {seeds}, expected 0-7")

    tables = load_json(runs_dir / "paper_tables.json")
    report.check(tables.get("coverage", {}).get("present") == EXPECTED_RUNS,
                 "paper_tables.json does not report 102 present runs")
    report.check(tables.get("coverage", {}).get("expected") == EXPECTED_RUNS,
                 "paper_tables.json does not expect 102 runs")

    report.ok(f"structure: {len(records)} runs, {len(pred_paths)} predictions, "
              f"{len(split_paths)} splits")
    return records, pred_paths


def verify_checksums(report: Report) -> None:
    checksum_path = ROOT / "SHA256SUMS"
    if not checksum_path.exists():
        report.failures.append("SHA256SUMS is missing")
        return

    seen = 0
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        name = name.lstrip("*").strip()
        path = ROOT / name
        if not path.is_file():
            report.failures.append(f"SHA256SUMS references missing file {name}")
            continue
        if sha256(path) != digest:
            report.failures.append(f"checksum mismatch: {name}")
        seen += 1

    listed = {line.split("  ", 1)[-1].lstrip("*").strip()
              for line in checksum_path.read_text(encoding="utf-8").splitlines()
              if line.strip()}
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts}
    missing = sorted(actual - listed)
    report.check(not missing, f"SHA256SUMS omits {len(missing)} files, e.g. {missing[:3]}")
    report.ok(f"checksums: {seen} files verified")


def verify_deep(report: Report, records: dict[str, dict]) -> None:
    try:
        import numpy as np
    except ImportError:
        report.failures.append("--deep requires NumPy")
        return

    pred_dir = ROOT / "results" / "predictions"
    checked = 0
    for stem, record in sorted(records.items()):
        with np.load(pred_dir / f"{stem}.npz", allow_pickle=False) as data:
            y_true = data["y_true"]
            clean_pred = data["clean_pred"]
            clean_acc = float((clean_pred == y_true).mean() * 100.0)
            # Per-run JSON stores four decimal places; NPZ stores full precision.
            report.check(abs(clean_acc - float(record["clean"])) < 5e-5,
                         f"{stem}: clean accuracy {clean_acc:.6f} != {record['clean']}")
            report.check(abs(float(data["clean_accuracy"]) * 100.0 - clean_acc) < 1e-6,
                         f"{stem}: NPZ clean_accuracy disagrees with predictions")

            for condition in ("snr30", "snr25", "snr20", "snr10", "snr0"):
                key = f"{condition}_pred"
                if key not in data.files:
                    continue
                preds = data[key]
                per_realization = (preds == y_true[None, :]).mean(axis=1) * 100.0
                recomputed = float(per_realization.mean())
                stored = float(record[condition])
                report.check(abs(recomputed - stored) < 5e-5,
                             f"{stem}: {condition} {recomputed:.6f} != {stored}")
                report.check(
                    abs(float(data[f"{condition}_accuracy"]) * 100.0 - recomputed) < 1e-6,
                    f"{stem}: NPZ {condition}_accuracy disagrees with predictions")
            checked += 1

    report.ok(f"accuracies: recomputed and matched for {checked} runs")

    with tempfile.TemporaryDirectory(prefix="artifact_verify_") as tmp:
        out_json = Path(tmp) / "paper_tables.json"
        out_md = Path(tmp) / "paper_tables.md"
        command = [
            sys.executable,
            str(ROOT / "experiments" / "make_paper_tables.py"),
            "--predictions-dir", str(ROOT / "results" / "predictions"),
            "--splits-dir", str(ROOT / "splits"),
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if completed.returncode != 0:
            report.failures.append(
                "table regeneration failed: " + (completed.stderr.strip() or completed.stdout.strip()))
            return

        released = load_json(ROOT / "results" / "paper_tables.json")
        regenerated = load_json(out_json)
        differences = compare(released, regenerated, ignore={"generated_utc"})
        report.check(not differences,
                     f"regenerated tables differ at {len(differences)} fields, "
                     f"e.g. {differences[:3]}")
        report.ok("tables: regenerated from predictions and matched released values")


def compare(left, right, ignore: set[str], path: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        differences: list[str] = []
        keys = (set(left) | set(right)) - ignore
        for key in sorted(keys):
            if key not in left or key not in right:
                differences.append(f"{path}/{key} (missing on one side)")
                continue
            differences.extend(compare(left[key], right[key], ignore, f"{path}/{key}"))
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [f"{path} (length {len(left)} != {len(right)})"]
        differences = []
        for index, (a, b) in enumerate(zip(left, right)):
            differences.extend(compare(a, b, ignore, f"{path}[{index}]"))
        return differences
    if isinstance(left, float) and isinstance(right, float):
        if abs(left - right) > 1e-9 * max(1.0, abs(left), abs(right)):
            return [f"{path} ({left} != {right})"]
        return []
    if left != right:
        return [f"{path} ({left!r} != {right!r})"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", action="store_true",
                        help="recompute accuracies and regenerate the tables")
    parser.add_argument("--no-checksums", action="store_true",
                        help="skip SHA256SUMS verification")
    args = parser.parse_args()

    report = Report()
    records, _ = check_structure(report)
    if not args.no_checksums:
        verify_checksums(report)
    if args.deep:
        verify_deep(report, records)

    for note in report.notes:
        print(f"[ok] {note}")
    for failure in report.failures:
        print(f"[fail] {failure}")

    if report.failures:
        print(f"\nFAILED: {len(report.failures)} check(s)")
        return 1
    print("\nPASSED: artifact is internally consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
