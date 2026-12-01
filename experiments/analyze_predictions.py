# -*- coding: UTF-8 -*-
"""Prediction-level audit for protocol v2.

Reads the immutable NPZ files written by ``train_gpu.save_test_predictions``
and produces the error-structure tables used in the paper: aggregate
confusion matrices, per-class recall, adjacent-load and cross-family error
shares, and optional paired deltas against a reference tag.

The script refuses smoke artifacts, legacy protocols, mixed splits, and
incomplete formal matrices.  It never fabricates numbers: if the formal
predictions are absent it fails with a non-zero exit code.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_ROOT = os.path.dirname(EXPERIMENT_DIR)
SCRIPT_DIR = os.path.join(V2_ROOT, "scripts")
sys.path.insert(0, EXPERIMENT_DIR)

from experiment_protocol import (  # noqa: E402
    PROTOCOL_ID,
    ProtocolViolation,
    ci95,
    holm_adjust,
    paired_test,
)


N_CLASSES = 15
CONDITION_RE = re.compile(r"^snr(-?\d+(?:\.\d+)?)_logits$")
FILE_RE = re.compile(r"^(?P<tag>.+)_seed(?P<seed>\d+)\.npz$")
REQUIRED_FIELDS = (
    "y_true",
    "clean_logits",
    "clean_pred",
    "protocol",
    "split_id",
    "tag",
    "seed",
)


def class_name(index: int) -> str:
    if index == 0:
        return "baseline"
    if 1 <= index <= 7:
        return f"outer L{index}"
    if 8 <= index <= 14:
        return f"inner L{index - 7}"
    raise ValueError(f"class index out of range: {index}")


def fault_family(index: int) -> str:
    if index == 0:
        return "baseline"
    if 1 <= index <= 7:
        return "outer"
    return "inner"


def load_index(index: int) -> int | None:
    if index == 0:
        return None
    return index if index <= 7 else index - 7


def _scalar(array: np.ndarray, name: str) -> Any:
    value = np.asarray(array)
    if value.shape not in ((), (1,)):
        raise ProtocolViolation(f"{name}: expected a scalar, got shape {value.shape}")
    return value.reshape(-1)[0].item()


def _condition_label(key: str) -> str:
    return key[: -len("_logits")]


def _check_int_labels(array: np.ndarray, name: str, ndim: int = 1) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim != ndim:
        raise ProtocolViolation(
            f"{name}: expected {ndim}-D labels, got {values.shape}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ProtocolViolation(f"{name}: expected integer labels, got {values.dtype}")
    if values.size and (values.min() < 0 or values.max() >= N_CLASSES):
        raise ProtocolViolation(f"{name}: labels outside [0, {N_CLASSES - 1}]")
    return values.astype(np.int64, copy=False)


def load_prediction(path: str) -> dict[str, Any]:
    """Load and validate one formal NPZ file."""
    name = os.path.basename(path)
    match = FILE_RE.fullmatch(name)
    if match is None:
        raise ProtocolViolation(f"{name}: expected <tag>_seed<seed>.npz")
    if name.startswith("smoke") or "_quarantine_smoke" in path.replace("\\", "/"):
        raise ProtocolViolation(f"{path}: smoke artifacts cannot enter the formal audit")

    with np.load(path, allow_pickle=False) as payload:
        missing = [key for key in REQUIRED_FIELDS if key not in payload.files]
        if missing:
            raise ProtocolViolation(f"{name}: missing fields {missing}")
        protocol = str(_scalar(payload["protocol"], f"{name}:protocol"))
        if protocol != PROTOCOL_ID:
            raise ProtocolViolation(
                f"{name}: protocol={protocol!r}, expected {PROTOCOL_ID!r}"
            )
        tag = str(_scalar(payload["tag"], f"{name}:tag"))
        seed = int(_scalar(payload["seed"], f"{name}:seed"))
        split_id = str(_scalar(payload["split_id"], f"{name}:split_id"))
        y_true = _check_int_labels(payload["y_true"], f"{name}:y_true")
        clean_logits = np.asarray(payload["clean_logits"], dtype=np.float64)
        clean_pred = _check_int_labels(payload["clean_pred"], f"{name}:clean_pred")

        if tag != match.group("tag") or seed != int(match.group("seed")):
            raise ProtocolViolation(
                f"{name}: tag/seed ({tag}/{seed}) disagree with the file name"
            )
        if clean_logits.ndim != 2 or clean_logits.shape != (y_true.size, N_CLASSES):
            raise ProtocolViolation(
                f"{name}: clean_logits shape {clean_logits.shape}, "
                f"expected {(y_true.size, N_CLASSES)}"
            )
        if not np.isfinite(clean_logits).all():
            raise ProtocolViolation(f"{name}: clean_logits contains non-finite values")
        if clean_pred.shape != y_true.shape:
            raise ProtocolViolation(f"{name}: clean_pred length mismatch")
        if not np.array_equal(clean_pred, clean_logits.argmax(axis=1)):
            raise ProtocolViolation(f"{name}: clean_pred disagrees with clean_logits")

        conditions: dict[str, dict[str, np.ndarray]] = {}
        for key in payload.files:
            found = CONDITION_RE.fullmatch(key)
            if found is None:
                continue
            label = _condition_label(key)
            logits = np.asarray(payload[key], dtype=np.float64)
            if logits.ndim != 3 or logits.shape[1:] != (y_true.size, N_CLASSES):
                raise ProtocolViolation(
                    f"{name}:{key} shape {logits.shape}, "
                    f"expected (draws, {y_true.size}, {N_CLASSES})"
                )
            if not np.isfinite(logits).all():
                raise ProtocolViolation(f"{name}:{key} contains non-finite values")
            pred = _check_int_labels(
                payload[f"{label}_pred"], f"{name}:{label}_pred", ndim=2
            )
            if pred.shape != logits.shape[:2]:
                raise ProtocolViolation(f"{name}:{label}_pred shape mismatch")
            if not np.array_equal(pred, logits.argmax(axis=-1)):
                raise ProtocolViolation(f"{name}:{label}_pred disagrees with logits")
            accuracy = float(_scalar(payload[f"{label}_accuracy"], f"{label}_accuracy"))
            recomputed = float((pred == y_true[None, :]).mean())
            if abs(accuracy - recomputed) > 1e-6:
                raise ProtocolViolation(
                    f"{name}:{label}_accuracy={accuracy:.6f} but predictions "
                    f"give {recomputed:.6f}"
                )
            std = (
                float(_scalar(payload[f"{label}_accuracy_std"], f"{label}_accuracy_std"))
                if f"{label}_accuracy_std" in payload.files
                else 0.0
            )
            conditions[label] = {
                "logits": logits,
                "pred": pred,
                "accuracy": recomputed,
                "accuracy_std": std,
                "snr_db": float(found.group(1)),
            }

        if "snr_levels" in payload.files:
            levels = np.asarray(payload["snr_levels"], dtype=np.float64).reshape(-1)
            expected = sorted(f"snr{int(v) if float(v).is_integer() else v}"
                              for v in levels)
            if sorted(conditions) != expected:
                raise ProtocolViolation(
                    f"{name}: snr_levels {levels.tolist()} disagree with "
                    f"stored conditions {sorted(conditions)}"
                )

    draws = {cond["logits"].shape[0] for cond in conditions.values()}
    if len(draws) > 1:
        raise ProtocolViolation(f"{name}: inconsistent draw counts {sorted(draws)}")

    clean = {
        "logits": clean_logits,
        "pred": clean_pred[None, :],
        "accuracy": float((clean_pred == y_true).mean()),
        "accuracy_std": 0.0,
    }
    return {
        "path": path,
        "tag": tag,
        "seed": seed,
        "split_id": split_id,
        "y_true": y_true,
        "clean": clean,
        "conditions": conditions,
    }


def discover_files(predictions_dir: str) -> list[str]:
    if not os.path.isdir(predictions_dir):
        raise FileNotFoundError(f"missing predictions directory: {predictions_dir}")
    files = sorted(glob.glob(os.path.join(predictions_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(
            f"no formal NPZ predictions in {predictions_dir}; "
            "run the frozen matrix on a CUDA host first"
        )
    return files


def load_all(predictions_dir: str,
             tags: Sequence[str] | None = None) -> dict[str, dict[int, dict[str, Any]]]:
    wanted = set(tags) if tags else None
    results: dict[str, dict[int, dict[str, Any]]] = {}
    split_by_seed: dict[int, tuple[str, str]] = {}
    for path in discover_files(predictions_dir):
        record = load_prediction(path)
        if wanted is not None and record["tag"] not in wanted:
            continue
        tag, seed = record["tag"], record["seed"]
        previous = results.get(tag, {}).get(seed)
        if previous is not None:
            raise ProtocolViolation(
                f"duplicate run for {tag}/seed{seed}: "
                f"{previous['path']} and {path}"
            )
        seen_split = split_by_seed.get(seed)
        if seen_split is not None and seen_split[0] != record["split_id"]:
            raise ProtocolViolation(
                f"seed {seed}: split_id mismatch between "
                f"{seen_split[1]} and {path}"
            )
        split_by_seed[seed] = (record["split_id"], path)
        results.setdefault(tag, {})[seed] = record
    if not results:
        raise FileNotFoundError(
            f"no predictions matched tags {sorted(wanted) if wanted else 'any'}"
        )
    return results


def load_split_index(splits_dir: str) -> dict[int, dict[str, str]]:
    path = os.path.join(splits_dir, "manifest_index.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing split index: {path}")
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        int(row["seed"]): {
            "split_id": row["split_id"],
            "manifest": row["manifest"],
            "manifest_path": resolve_manifest_path(splits_dir, row["manifest"]),
        }
        for row in rows
    }


def resolve_manifest_path(splits_dir: str, value: str) -> str:
    """Resolve the portable manifest field relative to the split directory."""
    if os.path.isabs(value) or re.match(r"^[A-Za-z]:[\\/]", value):
        return value
    return os.path.abspath(os.path.join(splits_dir, value))


def expected_test_labels(manifest: Mapping[str, Any]) -> np.ndarray:
    offsets: list[int] = []
    running = 0
    for entry in manifest["class_counts"]:
        offsets.append(running)
        running += int(entry["n_total"])
    labels = []
    for index in manifest["indices"]["test"]:
        found = max(i for i, start in enumerate(offsets) if start <= int(index))
        labels.append(found)
    return np.asarray(labels, dtype=np.int64)


def verify_splits(results: Mapping[str, Mapping[int, Mapping[str, Any]]],
                  splits_dir: str) -> None:
    """Bind every prediction file to the frozen manifest of its seed."""
    index = load_split_index(splits_dir)
    for tag, seeds in results.items():
        for seed, record in seeds.items():
            entry = index.get(seed)
            if entry is None:
                raise ProtocolViolation(f"{tag}/seed{seed}: no split manifest")
            if entry["split_id"] != record["split_id"]:
                raise ProtocolViolation(
                    f"{tag}/seed{seed}: split_id {record['split_id']} does not "
                    f"match manifest {entry['split_id']}"
                )
            with open(entry["manifest_path"], "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            expected = expected_test_labels(manifest)
            if expected.shape != record["y_true"].shape or not np.array_equal(
                expected, record["y_true"]
            ):
                raise ProtocolViolation(
                    f"{tag}/seed{seed}: y_true does not match the manifest test set"
                )


def expected_runs(tags: Sequence[str] | None = None) -> set[tuple[str, int]]:
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    from run_formal import formal_matrix  # local import keeps CLI startup cheap

    runs = formal_matrix()
    if tags:
        known = {run.tag for run in runs}
        unknown = sorted(set(tags) - known)
        if unknown:
            raise ProtocolViolation(f"unknown formal tags: {unknown}")
        wanted = set(tags)
        runs = [run for run in runs if run.tag in wanted]
    return {(run.tag, run.seed) for run in runs}


def check_coverage(results: Mapping[str, Mapping[int, Mapping[str, Any]]],
                   tags: Sequence[str] | None) -> dict[str, Any]:
    expected = expected_runs(tags)
    present = {(tag, seed) for tag, seeds in results.items() for seed in seeds}
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        preview = ", ".join(f"{tag}/seed{seed}" for tag, seed in missing[:6])
        raise ProtocolViolation(
            f"formal matrix incomplete: {len(present)}/{len(expected)} runs present; "
            f"missing {len(missing)} (e.g. {preview})"
        )
    if extra:
        raise ProtocolViolation(f"runs outside the formal matrix: {extra[:6]}")
    return {"expected": len(expected), "present": len(present)}


def condition_specs(record: Mapping[str, Any],
                    conditions: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    available = {"clean": record["clean"], **record["conditions"]}
    if conditions:
        missing = [name for name in conditions if name not in available]
        if missing:
            raise ProtocolViolation(
                f"{record['tag']}/seed{record['seed']}: missing conditions {missing}"
            )
        return {name: available[name] for name in conditions}
    return available


def has_condition(record: Mapping[str, Any], condition: str) -> bool:
    return condition == "clean" or condition in record["conditions"]


def confusion_counts(y_true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    flat = np.bincount(
        y_true.astype(np.int64) * N_CLASSES + pred.astype(np.int64),
        minlength=N_CLASSES * N_CLASSES,
    )
    return flat.reshape(N_CLASSES, N_CLASSES)


def error_structure(counts: np.ndarray) -> dict[str, Any]:
    total = int(counts.sum())
    correct = int(np.trace(counts))
    errors = total - correct
    adjacent = cross_family = baseline = 0
    for true_index in range(N_CLASSES):
        for pred_index in range(N_CLASSES):
            if true_index == pred_index:
                continue
            count = int(counts[true_index, pred_index])
            if count == 0:
                continue
            true_family, pred_family = fault_family(true_index), fault_family(pred_index)
            if "baseline" in (true_family, pred_family):
                baseline += count
            elif true_family != pred_family:
                cross_family += count
            elif abs(load_index(true_index) - load_index(pred_index)) == 1:
                adjacent += count

    support = counts.sum(axis=1)
    recall = np.divide(
        np.diag(counts), support,
        out=np.full(N_CLASSES, np.nan), where=support > 0,
    )
    pairs = [
        {
            "true": int(true_index),
            "pred": int(pred_index),
            "true_name": class_name(true_index),
            "pred_name": class_name(pred_index),
            "count": int(counts[true_index, pred_index]),
            "share_of_errors": (
                float(counts[true_index, pred_index]) / errors if errors else 0.0
            ),
        }
        for true_index in range(N_CLASSES)
        for pred_index in range(N_CLASSES)
        if true_index != pred_index and counts[true_index, pred_index] > 0
    ]
    pairs.sort(key=lambda row: row["count"], reverse=True)
    return {
        "units": total,
        "correct": correct,
        "errors": errors,
        "accuracy": float(correct / total) if total else float("nan"),
        "adjacent_load_errors": adjacent,
        "adjacent_load_share": float(adjacent / errors) if errors else 0.0,
        "cross_fault_family_errors": cross_family,
        "cross_fault_family_share": float(cross_family / errors) if errors else 0.0,
        "baseline_errors": baseline,
        "baseline_share": float(baseline / errors) if errors else 0.0,
        "per_class_recall": [
            {"class": i, "name": class_name(i),
             "support": int(support[i]), "recall": float(recall[i])}
            for i in range(N_CLASSES)
        ],
        "top_confusions": pairs[:10],
    }


def predict_units(spec: Mapping[str, Any], noise_mode: str) -> np.ndarray:
    logits = np.asarray(spec["logits"], dtype=np.float64)
    if logits.ndim == 2:
        return logits.argmax(axis=1)[None, :]
    if noise_mode == "draw":
        return np.asarray(spec["pred"], dtype=np.int64)
    if noise_mode == "meanlogit":
        return logits.mean(axis=0).argmax(axis=1)[None, :]
    raise ValueError(f"unknown noise mode: {noise_mode}")


def summarize_condition(records: Sequence[Mapping[str, Any]],
                        condition: str,
                        noise_mode: str) -> dict[str, Any]:
    accuracies: list[float] = []
    draw_sds: list[float] = []
    counts = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    runs: list[dict[str, Any]] = []
    for record in records:
        spec = condition_specs(record, [condition])[condition]
        units = predict_units(spec, noise_mode)
        matrix = confusion_counts(
            np.tile(record["y_true"], units.shape[0]), units.reshape(-1)
        )
        counts += matrix
        accuracy = float(np.trace(matrix) / matrix.sum())
        accuracies.append(accuracy)
        draw_sds.append(float(spec.get("accuracy_std", 0.0)))
        runs.append({
            "tag": record["tag"],
            "seed": record["seed"],
            "accuracy": accuracy,
            "draw_sd": float(spec.get("accuracy_std", 0.0)),
            "n_units": int(matrix.sum()),
        })
    interval = ci95(accuracies)
    structure = error_structure(counts)
    return {
        "condition": condition,
        "noise_mode": noise_mode,
        "n_runs": len(accuracies),
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_sd": (
            float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0
        ),
        "accuracy_ci95": interval,
        "draw_sd_mean": float(np.mean(draw_sds)),
        "runs": runs,
        "counts": counts,
        "structure": structure,
    }


def paired_table(results: Mapping[str, Mapping[int, Mapping[str, Any]]],
                 reference: str,
                 conditions: Sequence[str],
                 noise_mode: str) -> list[dict[str, Any]]:
    if reference not in results:
        raise ProtocolViolation(f"reference tag {reference!r} has no predictions")
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        base_runs = {
            seed: summarize_condition([record], condition, noise_mode)["accuracy_mean"]
            for seed, record in results[reference].items()
            if has_condition(record, condition)
        }
        for tag in sorted(results):
            if tag == reference:
                continue
            seeds = sorted(
                seed for seed in set(base_runs) & set(results[tag])
                if has_condition(results[tag][seed], condition)
            )
            if len(seeds) < 2:
                continue
            left = [base_runs[seed] for seed in seeds]
            right = [
                summarize_condition([results[tag][seed]], condition, noise_mode)
                ["accuracy_mean"]
                for seed in seeds
            ]
            test = paired_test(left, right)
            test.update({
                "condition": condition,
                "tag": tag,
                "reference": reference,
                "seeds": seeds,
            })
            rows.append(test)
    if rows:
        for row, adjusted in zip(rows, holm_adjust([r["p_raw"] for r in rows])):
            row["p_holm"] = adjusted
    return rows


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_outputs(out_dir: str,
                  results: Mapping[str, Mapping[int, Mapping[str, Any]]],
                  summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
                  paired: Sequence[Mapping[str, Any]],
                  args: argparse.Namespace,
                  coverage: Mapping[str, Any]) -> None:
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "protocol": PROTOCOL_ID,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "predictions_dir": os.path.abspath(args.predictions_dir),
        "splits_dir": os.path.abspath(args.splits_dir),
        "noise_mode": args.noise_mode,
        "reference": args.reference,
        "coverage": dict(coverage),
        "tags": sorted(results),
        "seeds": {tag: sorted(seeds) for tag, seeds in results.items()},
        "conditions": list(args.conditions),
        "summaries": {
            condition: {
                tag: {key: value for key, value in summary.items() if key != "counts"}
                for tag, summary in per_tag.items()
            }
            for condition, per_tag in summaries.items()
        },
        "paired": list(paired),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "condition", "tag", "n_runs", "accuracy_mean", "accuracy_sd",
            "ci95_low", "ci95_high", "draw_sd_mean", "errors",
            "adjacent_load_share", "cross_family_share", "baseline_share",
        ])
        for condition, per_tag in summaries.items():
            for tag, summary in per_tag.items():
                interval = summary["accuracy_ci95"] or (float("nan"), float("nan"))
                structure = summary["structure"]
                writer.writerow([
                    condition, tag, summary["n_runs"],
                    f"{summary['accuracy_mean']:.6f}",
                    f"{summary['accuracy_sd']:.6f}",
                    f"{interval[0]:.6f}", f"{interval[1]:.6f}",
                    f"{summary['draw_sd_mean']:.6f}",
                    structure["errors"],
                    f"{structure['adjacent_load_share']:.6f}",
                    f"{structure['cross_fault_family_share']:.6f}",
                    f"{structure['baseline_share']:.6f}",
                ])

    with open(os.path.join(out_dir, "per_class_recall.csv"), "w", newline="",
              encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "tag", "class", "name", "support", "recall"])
        for condition, per_tag in summaries.items():
            for tag, summary in per_tag.items():
                for row in summary["structure"]["per_class_recall"]:
                    writer.writerow([
                        condition, tag, row["class"], row["name"],
                        row["support"], f"{row['recall']:.6f}",
                    ])

    arrays: dict[str, np.ndarray] = {}
    tags = sorted(results)
    arrays["tags"] = np.asarray(tags)
    arrays["conditions"] = np.asarray(list(args.conditions))
    for condition, per_tag in summaries.items():
        for tag, summary in per_tag.items():
            arrays[f"{tag}__{condition}__counts"] = summary["counts"].astype(np.int64)
    np.savez_compressed(os.path.join(out_dir, "confusion_matrix.npz"), **arrays)

    lines = [
        "# Prediction audit (protocol v2)",
        "",
        f"- generated: {payload['generated_utc']}",
        f"- noise mode: `{args.noise_mode}`",
        f"- coverage: {coverage['present']}/{coverage['expected']} formal runs",
        "",
        "## Accuracy and error structure",
        "",
        "| condition | tag | n | accuracy (%) | 95% CI | adjacent-load share | "
        "cross-family share | baseline share |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for condition, per_tag in summaries.items():
        for tag, summary in per_tag.items():
            interval = summary["accuracy_ci95"]
            ci_text = (
                f"{interval[0] * 100:.2f} to {interval[1] * 100:.2f}"
                if interval else "n/a"
            )
            structure = summary["structure"]
            lines.append(
                f"| {condition} | {tag} | {summary['n_runs']} | "
                f"{summary['accuracy_mean'] * 100:.2f} | {ci_text} | "
                f"{structure['adjacent_load_share'] * 100:.1f}% | "
                f"{structure['cross_fault_family_share'] * 100:.1f}% | "
                f"{structure['baseline_share'] * 100:.1f}% |"
            )
    if paired:
        lines += [
            "",
            f"## Paired deltas vs `{args.reference}`",
            "",
            "| condition | tag | n | delta (pt) | 95% CI | p | p_Holm |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for row in paired:
            lines.append(
                f"| {row['condition']} | {row['tag']} | {row['n']} | "
                f"{row['mean_delta'] * 100:+.2f} | "
                f"{row['ci_low'] * 100:+.2f} to {row['ci_high'] * 100:+.2f} | "
                f"{row['p_raw']:.4g} | {row['p_holm']:.4g} |"
            )
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    print(f"wrote {out_dir}")
    for condition, per_tag in summaries.items():
        for tag, summary in per_tag.items():
            print(
                f"  {condition:6s} {tag:18s} n={summary['n_runs']:2d} "
                f"acc={summary['accuracy_mean'] * 100:6.2f}% "
                f"adj={summary['structure']['adjacent_load_share'] * 100:5.1f}% "
                f"cross={summary['structure']['cross_fault_family_share'] * 100:5.1f}%"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir",
                        default=os.path.join(V2_ROOT, "results", "predictions"))
    parser.add_argument("--splits-dir", default=os.path.join(V2_ROOT, "splits"))
    parser.add_argument("--out-dir",
                        default=os.path.join(V2_ROOT, "results", "analysis"))
    parser.add_argument("--tags", nargs="+", default=None)
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="default: every condition stored in the NPZ files")
    parser.add_argument("--noise-mode", choices=("draw", "meanlogit"), default="draw")
    parser.add_argument("--reference", default=None,
                        help="tag used for paired deltas, e.g. b2")
    parser.add_argument("--allow-partial", action="store_true",
                        help="skip the frozen 102-run coverage check (debug only)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results = load_all(args.predictions_dir, args.tags)
    verify_splits(results, args.splits_dir)
    coverage = (
        {"expected": -1, "present": sum(len(seeds) for seeds in results.values())}
        if args.allow_partial
        else check_coverage(results, args.tags)
    )

    if args.conditions:
        args.conditions = list(args.conditions)
    else:
        found = {name for seeds in results.values() for record in seeds.values()
                 for name in ("clean", *record["conditions"])}

        def condition_key(name: str) -> tuple[int, float]:
            return (0, 0.0) if name == "clean" else (1, -float(name[3:]))

        args.conditions = sorted(found, key=condition_key)

    if args.reference and args.reference not in results:
        raise ProtocolViolation(f"reference tag {args.reference!r} not found")

    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for condition in args.conditions:
        summaries[condition] = {}
        for tag in sorted(results):
            records = [
                record for record in results[tag].values()
                if has_condition(record, condition)
            ]
            if not records:
                continue
            summaries[condition][tag] = summarize_condition(
                records, condition, args.noise_mode
            )

    paired = (
        paired_table(results, args.reference, args.conditions, args.noise_mode)
        if args.reference else []
    )
    write_outputs(args.out_dir, results, summaries, paired, args, coverage)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ProtocolViolation, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
