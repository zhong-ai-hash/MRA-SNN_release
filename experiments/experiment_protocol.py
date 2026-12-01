# -*- coding: UTF-8 -*-
"""Strict result loading and paired statistics for protocol v2."""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats as st


PROTOCOL_ID = "v2_train_val_test"
REQUIRED_FIELDS = (
    "tag",
    "seed",
    "protocol",
    "split_id",
    "test_evaluated_after_selection",
)


class ProtocolViolation(RuntimeError):
    """Raised when a result cannot be used as protocol-v2 evidence."""


def _read_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ProtocolViolation(f"{path}: expected a JSON object")
    return payload


def load_results(results_dir: str) -> dict[str, dict[int, dict[str, Any]]]:
    """Load v2 results, rejecting legacy, mixed-split, and duplicate runs."""
    files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"no result JSON files in {results_dir}")

    results: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    split_by_seed: dict[int, tuple[str, str]] = {}
    for path in files:
        row = _read_json(path)
        missing = [key for key in REQUIRED_FIELDS if key not in row]
        if missing:
            raise ProtocolViolation(f"{path}: missing fields {missing}")
        if row["protocol"] != PROTOCOL_ID:
            raise ProtocolViolation(
                f"{path}: protocol={row['protocol']!r}, expected {PROTOCOL_ID!r}"
            )
        if row["test_evaluated_after_selection"] is not True:
            raise ProtocolViolation(
                f"{path}: test was not explicitly marked as post-selection"
            )
        tag = str(row["tag"])
        seed = int(row["seed"])
        if tag in results and seed in results[tag]:
            raise ProtocolViolation(f"{path}: duplicate result for {tag}/seed{seed}")
        split_id = str(row["split_id"])
        previous = split_by_seed.get(seed)
        if previous is not None and previous[0] != split_id:
            raise ProtocolViolation(
                f"seed {seed}: split_id mismatch between {previous[1]} and {path}"
            )
        split_by_seed[seed] = (split_id, path)
        results[tag][seed] = row
    return dict(results)


def metric_value(row: Mapping[str, Any], metric: str) -> float | None:
    value = row.get(f"test_{metric}", row.get(metric))
    if value is None:
        return None
    return float(value)


def discover_metrics(results: Mapping[str, Mapping[int, Mapping[str, Any]]]) -> list[str]:
    metrics: list[str] = []
    if any(metric_value(row, "clean") is not None
           for rows in results.values() for row in rows.values()):
        metrics.append("clean")
    snrs: set[int] = set()
    for rows in results.values():
        for row in rows.values():
            for key in row:
                match = re.fullmatch(r"snr(\d+)", key)
                if match:
                    snrs.add(int(match.group(1)))
    metrics.extend(f"snr{snr}" for snr in sorted(snrs, reverse=True))
    return metrics


def summarize(values: Iterable[float]) -> tuple[float, float, int]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        raise ValueError("cannot summarize an empty sequence")
    sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), sd, int(array.size)


def ci95(values: Sequence[float]) -> tuple[float, float] | None:
    array = np.asarray(values, dtype=float)
    n = int(array.size)
    if n < 2:
        return None
    critical = float(st.t.ppf(0.975, n - 1))
    half = critical * array.std(ddof=1) / np.sqrt(n)
    return float(array.mean() - half), float(array.mean() + half)


def paired_test(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError("paired samples must be equal-length one-dimensional arrays")
    n = int(xa.size)
    if n < 2:
        raise ValueError("paired testing requires at least two pairs")
    delta = xb - xa
    sd = float(delta.std(ddof=1))
    t_stat, p_value = st.ttest_rel(xb, xa)
    critical = float(st.t.ppf(0.975, n - 1))
    half = critical * sd / np.sqrt(n)
    return {
        "n": n,
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "mean_delta": float(delta.mean()),
        "sd_delta": sd,
        "t": float(t_stat),
        "p_raw": float(p_value),
        "ci_low": float(delta.mean() - half),
        "ci_high": float(delta.mean() + half),
        "t_critical": critical,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = [float(value) for value in p_values]
    count = len(values)
    order = sorted(range(count), key=lambda index: values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def common_seeds(
    left: Mapping[int, Mapping[str, Any]],
    right: Mapping[int, Mapping[str, Any]],
) -> list[int]:
    return sorted(set(left) & set(right))


def paired_metric_table(
    left: Mapping[int, Mapping[str, Any]],
    right: Mapping[int, Mapping[str, Any]],
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    seeds = common_seeds(left, right)
    if len(seeds) < 2:
        raise ProtocolViolation("fewer than two common seeds for paired testing")
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        xa = [metric_value(left[seed], metric) for seed in seeds]
        xb = [metric_value(right[seed], metric) for seed in seeds]
        if any(value is None for value in xa + xb):
            continue
        row = paired_test([float(value) for value in xa],
                          [float(value) for value in xb])
        row["metric"] = metric
        rows.append(row)
    if not rows:
        raise ProtocolViolation("no requested metric is present in both tags")
    for row, adjusted in zip(rows, holm_adjust([row["p_raw"] for row in rows])):
        row["p_holm"] = adjusted
    return rows
