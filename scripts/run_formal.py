#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Build or execute the frozen 102-run formal experiment matrix."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(V2_ROOT, "experiments", "train_gpu.py")
DATA_LIST = os.path.join(V2_ROOT, "experiments", "mfpt15c", "files_list.txt")
SPLITS_DIR = os.path.join(V2_ROOT, "splits")
RESULTS_DIR = os.path.join(V2_ROOT, "results")
MODELS_DIR = os.path.join(V2_ROOT, "models")
LOGS_DIR = os.path.join(V2_ROOT, "logs")


def format_command(command: list[str]) -> str:
    """Return a copy-pasteable command for the host that produced the log."""
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


@dataclass(frozen=True)
class RunSpec:
    group: str
    tag: str
    seed: int
    variant: str = ""
    train_snr: float | None = None
    test_snr: tuple[float, ...] = (30.0, 25.0, 20.0)

    def command(self, python: str, epochs: int, workers: int,
                n_draw: int) -> list[str]:
        command = [
            python,
            TRAIN_SCRIPT,
            "--data", DATA_LIST,
            "--epochs", str(epochs),
            "--workers", str(workers),
            "--seed", str(self.seed),
            "--tag", self.tag,
            "--report", "best",
            "--eval-every", "1",
            "--n-draw", str(n_draw),
            "--selection", "train-distribution",
            "--splits-dir", SPLITS_DIR,
            "--results-dir", RESULTS_DIR,
            "--models-dir", MODELS_DIR,
            "--logs-dir", LOGS_DIR,
            "--test-snr", *[str(value) for value in self.test_snr],
        ]
        if self.variant:
            command.extend(["--variant", self.variant])
        if self.train_snr is not None:
            command.extend(["--train-snr", str(self.train_snr)])
        return command


CLEAN_TAGS = [
    ("b2", ""),
    ("g3_noASN", "noASN"),
    ("g3_noCA", "noCA"),
    ("g3_noRA", "noRA"),
    ("g3c_noCEonly", "noCEonly"),
    ("g3b_noCAfull", "noCAfull"),
    ("g3b_noSAfull", "noSAfull"),
    ("g4_revin", "revin"),
    ("g4b_revinsub", "revinsub"),
]

NOISE_TAGS = [
    ("g5_base_tr0", "", 0.0),
    ("g5_revin_tr0", "revin", 0.0),
    ("g5_revinsub_tr0", "revinsub", 0.0),
    ("g5_base_tr10", "", 10.0),
    ("g5_revin_tr10", "revin", 10.0),
    ("g5_revinsub_tr10", "revinsub", 10.0),
]


def formal_matrix() -> list[RunSpec]:
    runs = [
        RunSpec("clean", tag, seed, variant)
        for tag, variant in CLEAN_TAGS
        for seed in range(8)
    ]
    runs.extend(
        RunSpec(
            "noise-trained",
            tag,
            seed,
            variant,
            train_snr=snr,
            test_snr=(10.0, 0.0),
        )
        for tag, variant, snr in NOISE_TAGS
        for seed in range(5)
    )
    if len(runs) != 102:
        raise AssertionError(f"formal matrix has {len(runs)} runs, expected 102")
    return runs


def load_split_index() -> dict[int, dict[str, str]]:
    path = os.path.join(SPLITS_DIR, "manifest_index.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"missing {path}; run v2/scripts/generate_manifests.py first"
        )
    with open(path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        int(row["seed"]): {
            "split_id": row["split_id"],
            "manifest": row["manifest"],
            "manifest_path": resolve_manifest_path(row["manifest"]),
        }
        for row in rows
    }


def resolve_manifest_path(value: str) -> str:
    """Resolve a portable manifest name without assuming the current cwd."""
    if os.path.isabs(value) or re.match(r"^[A-Za-z]:[\\/]", value):
        return value
    return os.path.abspath(os.path.join(SPLITS_DIR, value))


def preflight(runs: list[RunSpec]) -> dict[str, Any]:
    if not os.path.isfile(TRAIN_SCRIPT):
        raise FileNotFoundError(TRAIN_SCRIPT)
    with open(DATA_LIST, "r", encoding="utf-8") as fh:
        entries = [line.strip() for line in fh if line.strip()]
    base = os.path.dirname(DATA_LIST)
    files = [
        entry if os.path.isabs(entry) else os.path.join(base, entry)
        for entry in entries
    ]
    missing = [path for path in files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} data files missing, e.g. {missing[0]}")

    split_index = load_split_index()
    needed_seeds = sorted({run.seed for run in runs})
    missing_seeds = [seed for seed in needed_seeds if seed not in split_index]
    if missing_seeds:
        raise FileNotFoundError(f"no split manifest for seeds {missing_seeds}")

    for seed in needed_seeds:
        manifest_path = split_index[seed]["manifest_path"]
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(manifest_path)

    try:
        import torch

        torch_info = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpu_names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ] if torch.cuda.is_available() else [],
        }
    except Exception as exc:  # pragma: no cover - environment diagnosis
        torch_info = {"import_error": repr(exc)}

    return {
        "cwd": V2_ROOT,
        "python": sys.executable,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "n_data_files": len(files),
        "n_runs": len(runs),
        "seeds": needed_seeds,
        "splits": {
            str(seed): {
                "split_id": split_index[seed]["split_id"],
                "manifest": split_index[seed]["manifest"],
            }
            for seed in needed_seeds
        },
        "torch": torch_info,
    }


def write_plan(runs: list[RunSpec], plan: dict[str, Any], args: argparse.Namespace) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    entries = []
    for run in runs:
        command = run.command(args.python, args.epochs, args.workers, args.n_draw)
        entries.append(
            {
                "group": run.group,
                "tag": run.tag,
                "seed": run.seed,
                "variant": run.variant or "base",
                "train_snr": run.train_snr,
                "test_snr": list(run.test_snr),
                "split_id": plan["splits"][str(run.seed)]["split_id"],
                "manifest": plan["splits"][str(run.seed)]["manifest"],
                "result": os.path.relpath(
                    os.path.join(RESULTS_DIR, f"{run.tag}_seed{run.seed}.json"),
                    V2_ROOT,
                ),
                "prediction": os.path.relpath(
                    os.path.join(
                        RESULTS_DIR, "predictions", f"{run.tag}_seed{run.seed}.npz"
                    ),
                    V2_ROOT,
                ),
                "log": os.path.relpath(
                    os.path.join(LOGS_DIR, f"{run.tag}_seed{run.seed}.log"),
                    V2_ROOT,
                ),
                "command": command,
                "command_shell": format_command(command),
            }
        )

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "executed": False,
        "preflight": plan,
        "runs": entries,
    }
    plan_json = os.path.join(LOGS_DIR, "formal_plan.json")
    with open(plan_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    plan_csv = os.path.join(LOGS_DIR, "formal_plan.csv")
    with open(plan_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "group", "tag", "seed", "variant", "train_snr", "test_snr",
                "split_id", "manifest", "result", "prediction", "log",
                "command_shell",
            ],
        )
        writer.writeheader()
        for entry in entries:
            row = dict(entry)
            row["test_snr"] = " ".join(str(value) for value in entry["test_snr"])
            row.pop("command")
            writer.writerow(row)

    print(f"formal runs: {len(entries)}")
    print(f"plan: {plan_json}")
    print(f"csv:  {plan_csv}")


def execute(runs: list[RunSpec], plan: dict[str, Any], args: argparse.Namespace) -> int:
    gpu_ready = bool(plan["torch"].get("cuda_available"))
    if not gpu_ready and not args.allow_cpu:
        print(
            "refusing to execute 102 formal runs without CUDA; "
            "use --allow-cpu only for a deliberate smoke run",
            file=sys.stderr,
        )
        return 2

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    journal_path = os.path.join(LOGS_DIR, "formal_runs.jsonl")
    failures = 0
    started_all = time.time()

    for index, run in enumerate(runs, start=1):
        result_path = os.path.join(RESULTS_DIR, f"{run.tag}_seed{run.seed}.json")
        log_path = os.path.join(LOGS_DIR, f"{run.tag}_seed{run.seed}.log")
        if args.skip_existing and os.path.isfile(result_path):
            print(f"[{index:3d}/102] skip {run.tag} seed={run.seed}")
            continue

        command = run.command(args.python, args.epochs, args.workers, args.n_draw)
        checkpoint = os.path.join(MODELS_DIR, f"{run.tag}_seed{run.seed}_v2.pth")
        if args.resume and os.path.isfile(checkpoint):
            command.append("--resume")

        environment = os.environ.copy()
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        environment["PYTHONHASHSEED"] = "0"
        environment.setdefault("MPLBACKEND", "Agg")
        started = time.time()
        print(f"[{index:3d}/102] run  {run.tag} seed={run.seed}")
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("$ " + format_command(command) + "\n")
            log.flush()
            completed = subprocess.run(
                command,
                cwd=V2_ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.time() - started
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tag": run.tag,
            "seed": run.seed,
            "split_id": plan["splits"][str(run.seed)]["split_id"],
            "returncode": completed.returncode,
            "seconds": round(elapsed, 3),
            "result_exists": os.path.isfile(result_path),
            "log": log_path,
            "command_shell": format_command(command),
        }
        with open(journal_path, "a", encoding="utf-8") as journal:
            journal.write(json.dumps(record, ensure_ascii=False) + "\n")
        if completed.returncode != 0 or not os.path.isfile(result_path):
            failures += 1
            print(f"[FAIL] see {log_path}")
            if args.stop_on_error:
                break
        else:
            print(f"[done] {elapsed / 60:.1f} min")

    print(f"elapsed: {(time.time() - started_all) / 3600:.2f} h; failures={failures}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-draw", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    runs = formal_matrix()
    if args.limit:
        runs = runs[: args.limit]
    plan = preflight(runs)
    write_plan(runs, plan, args)
    if args.execute:
        return execute(runs, plan, args)
    print("dry-run only; pass --execute on a CUDA host to start the matrix")
    return 0


if __name__ == "__main__":
    sys.exit(main())
