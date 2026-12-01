#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Build a self-contained cloud bundle for the frozen 102-run matrix.

The bundle keeps the v2 directory layout so that ``run_formal.py`` and
``train_gpu.py`` resolve every path relative to their own location.  The
MFPT ``.mat`` files are copied next to a filename-only ``files_list.txt``;
the split signature depends on basename, byte size and segment count, so
this relocation does not change any ``split_id``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone


V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT_DIR = os.path.join(V2_ROOT, "experiments")
SPLITS_DIR = os.path.join(V2_ROOT, "splits")
DEFAULT_OUT = os.path.join(V2_ROOT, "dist", "mra_snn_v2_cloud")
DEFAULT_ZIP = os.path.join(V2_ROOT, "dist", "mra_snn_v2_cloud.zip")

EXPECTED_COUNTS = {"train": 1155, "val": 315, "test": 630}
EXPECTED_PER_CLASS = {"train": 77, "val": 21, "test": 42}
EXPECTED_SEEDS = list(range(8))


def dataset_signature(records: list[dict[str, object]]) -> str:
    text = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def local_data_files() -> list[str]:
    data_list = os.path.join(EXPERIMENT_DIR, "mfpt15c", "files_list.txt")
    with open(data_list, "r", encoding="utf-8") as handle:
        entries = [line.strip() for line in handle if line.strip()]
    base = os.path.dirname(data_list)
    files = [
        entry if os.path.isabs(entry) else os.path.normpath(os.path.join(base, entry))
        for entry in entries
    ]
    missing = [path for path in files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} data files missing: {missing[0]}")
    if len(files) != 15:
        raise ValueError(f"expected 15 MFPT files, found {len(files)}")
    return files


def load_manifests() -> list[dict]:
    manifests = []
    for seed in EXPECTED_SEEDS:
        path = os.path.join(SPLITS_DIR, f"mfpt15c_seed{seed}_sigbfd49e92_v2.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with open(path, "r", encoding="utf-8") as handle:
            manifests.append(json.load(handle))
    return manifests


def check_sources(files: list[str], manifests: list[dict]) -> str:
    expected = dataset_signature(
        [
            {
                "basename": os.path.basename(path),
                "bytes": os.path.getsize(path),
                "segments": int(manifests[0]["class_counts"][index]["n_total"]),
            }
            for index, path in enumerate(files)
        ]
    )
    for manifest in manifests:
        if manifest["dataset_signature"] != expected:
            raise ValueError(
                f"seed {manifest['seed']} signature {manifest['dataset_signature']} "
                f"!= recomputed {expected}"
            )
        if manifest["counts"] != EXPECTED_COUNTS:
            raise ValueError(f"seed {manifest['seed']} counts {manifest['counts']}")
        for class_row in manifest["class_counts"]:
            if class_row["file"] != os.path.basename(files[class_row["class_index"]]):
                raise ValueError(
                    f"class {class_row['class_index']} file order mismatch: "
                    f"{class_row['file']} vs {os.path.basename(files[class_row['class_index']])}"
                )
            split = {
                "train": class_row["n_train"],
                "val": class_row["n_val"],
                "test": class_row["n_test"],
            }
            if split != EXPECTED_PER_CLASS:
                raise ValueError(f"seed {manifest['seed']} class split {split}")
    split_ids = {manifest["split_id"] for manifest in manifests}
    if len(split_ids) != 8:
        raise ValueError("the eight seeds do not have eight distinct split_ids")
    return expected


RUNBOOK = """# MRA-SNN v2 cloud runbook

Frozen protocol: per-class stratified **55/15/30** (1155 / 315 / 630).
Formal matrix: **102 runs** = 9 clean-training configs x 8 seeds +
6 noise-training configs x 5 seeds.  Do not edit the split manifests.

## 1. Environment

Use a CUDA GPU instance with Python 3.10+ and roughly 3 GB free disk for
code/data plus space for 102 result files.  Checkpoints add about 0.7 GB.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build that matches the instance driver first, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
```

`requirements.txt` accepts any torch >= 2.0; it will not replace a CUDA
wheel that is already installed.

## 2. Preflight

```bash
python verify_bundle.py
```

This must print `PASS` for data signature, split counts, package imports
and CUDA.  On a CPU-only laptop use `--allow-cpu` only to inspect the
bundle, never to produce formal evidence.

Then regenerate the run plan on this host:

```bash
python scripts/run_formal.py --python "$(command -v python)" --workers 4
```

Confirm the plan says `formal runs: 102` and `cuda_available: true`.
Do not execute the `command` strings stored in `logs/formal_plan.json`;
they are a record of the dry-run host.

## 3. Formal run

```bash
python scripts/run_formal.py --python "$(command -v python)" \
  --execute --workers 4 --stop-on-error
```

Resume after an interruption:

```bash
python scripts/run_formal.py --python "$(command -v python)" \
  --execute --workers 4 --resume --skip-existing --stop-on-error
```

Each run writes one JSON, one prediction NPZ, one checkpoint and one log.
The test set is evaluated once, after validation-based checkpoint
selection.

## 4. Post-run analysis

```bash
python experiments/analyze_predictions.py --reference b2 \
  --out-dir results/analysis
```

This refuses to run unless all 102 predictions are present and every NPZ
carries the frozen protocol and the correct `split_id`.

## 5. Collect artifacts

```bash
tar -czf mra_snn_v2_outputs.tar.gz results models logs splits
```

Send back `results/`, `logs/` and `splits/` at minimum.  Keep `models/`
if the planned inference-side firing-rate and membrane-potential
diagnostics will be run on the same checkpoints.

## 6. Invariants

- Dataset signature: `bfd49e9274813f05e7d56c9fb71cb80b4746acaa91a43a6425e63388617475b2`
- Seeds 0-7 split IDs: `4f7a7d6d533dc4b26e2f`, `d68c0447ed7c40ab252a`,
  `7fe9babaed4b4a29be77`, `4f99ffc4b50b1e4c4491`, `aa809b1be26e0c8b0fb3`,
  `d58ad6709eb7323aed91`, `e7d2ac25b9c9ae885e46`, `64114c034e9dd52d9986`
- Do not merge results from the old protocol, smoke runs, or CPU runs.
"""


VERIFY = '''#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Validate a relocated MRA-SNN cloud bundle before formal execution."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys


ROOT = os.path.dirname(os.path.abspath(__file__))
EXPECTED_COUNTS = {"train": 1155, "val": 315, "test": 630}
EXPECTED_PER_CLASS = {"train": 77, "val": 21, "test": 42}


def signature(records):
    text = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    failures = []
    warnings = []

    def check(condition, label, detail=""):
        print(("PASS  " if condition else "FAIL  ") + label + (f" :: {detail}" if detail else ""))
        if not condition:
            failures.append(label)

    data_dir = os.path.join(ROOT, "experiments", "mfpt15c")
    list_path = os.path.join(data_dir, "files_list.txt")
    with open(list_path, "r", encoding="utf-8") as handle:
        names = [line.strip() for line in handle if line.strip()]
    check(len(names) == 15, "15 data entries", str(len(names)))
    paths = [os.path.join(data_dir, name) for name in names]
    check(all(os.path.isfile(path) for path in paths), "all .mat files present")
    check(all(os.path.basename(name) == name for name in names),
          "files_list.txt is filename-only", names[0] if names else "")

    with open(os.path.join(ROOT, "splits", "manifest_index.csv"),
              "r", newline="", encoding="utf-8") as handle:
        index = {int(row["seed"]): row for row in csv.DictReader(handle)}
    check(sorted(index) == list(range(8)), "index covers seeds 0-7")

    manifests = {}
    for seed in range(8):
        path = os.path.join(ROOT, "splits", index[seed]["manifest"])
        check(os.path.isfile(path), f"seed {seed} manifest exists")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifests[seed] = manifest
        check(manifest["protocol"] == "stratified-per-class_train_val_test",
              f"seed {seed} protocol")
        check(manifest["counts"] == EXPECTED_COUNTS, f"seed {seed} counts",
              str(manifest["counts"]))
        check(manifest["ratios"] == {"train": 0.55, "val": 0.15, "test": 0.3},
              f"seed {seed} ratios", str(manifest["ratios"]))
        check(all({k: row["n_" + k] for k in EXPECTED_PER_CLASS} == EXPECTED_PER_CLASS
                  for row in manifest["class_counts"]),
              f"seed {seed} per-class 77/21/42")
        check(manifest["split_id"] == index[seed]["split_id"],
              f"seed {seed} split_id matches index")

    if manifests:
        records = [
            {
                "basename": os.path.basename(path),
                "bytes": os.path.getsize(path) if os.path.isfile(path) else -1,
                "segments": int(manifests[0]["class_counts"][i]["n_total"]),
            }
            for i, path in enumerate(paths)
        ]
        computed = signature(records)
        check(all(m["dataset_signature"] == computed for m in manifests.values()),
              "dataset signature", computed)
        check(len({m["split_id"] for m in manifests.values()}) == 8,
              "eight distinct split_ids")

    os.environ.setdefault("MPLBACKEND", "Agg")
    for module in ("numpy", "scipy", "torch", "matplotlib"):
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "?")
            check(True, f"import {module}", str(version))
        except Exception as exc:
            check(False, f"import {module}", repr(exc))

    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        detail = (
            f"{torch.version.cuda}; " + ", ".join(
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            )
            if cuda else "no CUDA device"
        )
        if cuda:
            check(True, "CUDA available", detail)
        elif args.allow_cpu:
            warnings.append("CUDA unavailable; --allow-cpu is inspection only")
            print("WARN  CUDA unavailable :: inspection only")
        else:
            check(False, "CUDA available", detail)
    except Exception as exc:
        check(False, "CUDA check", repr(exc))

    results = os.path.join(ROOT, "results")
    stale = [
        name for name in os.listdir(results)
        if name not in {".gitkeep"}
    ] if os.path.isdir(results) else []
    check(not stale, "results directory is clean", ", ".join(stale[:3]))

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("PASS: bundle is ready for the formal GPU run")
    for item in warnings:
        print(f"WARN: {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def copy_file(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def build(out_dir: str, zip_path: str) -> None:
    if not os.path.isdir(EXPERIMENT_DIR):
        raise FileNotFoundError(EXPERIMENT_DIR)
    files = local_data_files()
    manifests = load_manifests()
    signature = check_sources(files, manifests)

    resolved_out = os.path.abspath(out_dir)
    dist_root = os.path.abspath(os.path.join(V2_ROOT, "dist"))
    if os.path.commonpath([resolved_out, dist_root]) != dist_root:
        raise ValueError(f"refusing to clear a path outside {dist_root}: {resolved_out}")
    if os.path.isdir(resolved_out):
        shutil.rmtree(resolved_out)
    os.makedirs(resolved_out)

    for name in sorted(os.listdir(EXPERIMENT_DIR)):
        src = os.path.join(EXPERIMENT_DIR, name)
        if os.path.isfile(src) and (name.endswith(".py") or name == "requirements.txt"):
            copy_file(src, os.path.join(resolved_out, "experiments", name))

    data_out = os.path.join(resolved_out, "experiments", "mfpt15c")
    os.makedirs(data_out, exist_ok=True)
    for path in files:
        copy_file(path, os.path.join(data_out, os.path.basename(path)))
    with open(os.path.join(data_out, "files_list.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(os.path.basename(path) for path in files) + "\n")

    for name in ("run_formal.py", "generate_manifests.py"):
        copy_file(
            os.path.join(V2_ROOT, "scripts", name),
            os.path.join(resolved_out, "scripts", name),
        )

    for name in sorted(os.listdir(SPLITS_DIR)):
        if name.endswith(".json") or name == "manifest_index.csv":
            copy_file(
                os.path.join(SPLITS_DIR, name),
                os.path.join(resolved_out, "splits", name),
            )

    for name in ("results", "models", "logs"):
        os.makedirs(os.path.join(resolved_out, name), exist_ok=True)
        with open(os.path.join(resolved_out, name, ".gitkeep"), "w", encoding="utf-8"):
            pass

    with open(os.path.join(resolved_out, "RUNBOOK.md"), "w", encoding="utf-8") as handle:
        handle.write(RUNBOOK)
    with open(os.path.join(resolved_out, "verify_bundle.py"), "w", encoding="utf-8") as handle:
        handle.write(VERIFY)

    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "v2_train_val_test",
        "split_ratios": {"train": 0.55, "val": 0.15, "test": 0.30},
        "counts": EXPECTED_COUNTS,
        "per_class": EXPECTED_PER_CLASS,
        "dataset_signature": signature,
        "split_ids": {str(m["seed"]): m["split_id"] for m in manifests},
        "formal_runs": 102,
        "matrix": {
            "clean_training": {"configs": 9, "seeds": 8, "runs": 72},
            "noise_training": {"configs": 6, "seeds": 5, "runs": 30},
        },
        "data_files": [
            {
                "name": os.path.basename(path),
                "bytes": os.path.getsize(path),
                "sha256": sha256_file(path),
            }
            for path in files
        ],
    }
    with open(os.path.join(resolved_out, "BUNDLE_INFO.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    checksum_path = os.path.join(resolved_out, "SHA256SUMS.txt")
    lines = []
    for root, dirs, names in os.walk(resolved_out):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(root, name)
            if os.path.abspath(path) == os.path.abspath(checksum_path):
                continue
            rel = os.path.relpath(path, resolved_out).replace(os.sep, "/")
            lines.append(f"{sha256_file(path)}  {rel}")
    with open(checksum_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")

    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    if os.path.isfile(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for root, dirs, names in os.walk(resolved_out):
            dirs.sort()
            for name in sorted(names):
                path = os.path.join(root, name)
                rel = os.path.relpath(path, os.path.dirname(resolved_out))
                archive.write(path, rel.replace(os.sep, "/"))

    total_bytes = sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, names in os.walk(resolved_out)
        for name in names
    )
    print(f"bundle: {resolved_out}")
    print(f"zip:    {zip_path} ({os.path.getsize(zip_path):,} bytes)")
    print(f"files:  {len(lines)} ({total_bytes:,} bytes uncompressed)")
    print(f"signature: {signature}")
    print("next: python verify_bundle.py  (inside the bundle, on the GPU host)")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--zip", default=DEFAULT_ZIP)
    args = parser.parse_args()
    build(args.out_dir, args.zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
