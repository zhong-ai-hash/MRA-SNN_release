# -*- coding: UTF-8 -*-
"""Build the paper's result tables from the frozen v2 predictions.

Every number written by this script is recomputed from
``results/predictions/*.npz``.  The script refuses to run on a partial or
mixed-protocol matrix.  Outputs:

  results/paper_tables.json
  results/paper_tables.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_predictions import (  # noqa: E402
    check_coverage,
    error_structure,
    load_all,
    summarize_condition,
    verify_splits,
)
from experiment_protocol import ci95, holm_adjust, paired_test  # noqa: E402


ATTENTION_TAGS = [
    "b2",
    "g3_noASN",
    "g3c_noCEonly",
    "g3_noCA",
    "g3_noRA",
    "g3b_noCAfull",
    "g3b_noSAfull",
]
ATTENTION_CONDITIONS = ["clean", "snr30", "snr25", "snr20"]

NORM_GROUPS = {
    "clean": ["b2", "g4_revin", "g4b_revinsub"],
    "train0": ["g5_base_tr0", "g5_revin_tr0", "g5_revinsub_tr0"],
    "train10": ["g5_base_tr10", "g5_revin_tr10", "g5_revinsub_tr10"],
}
NORM_CONDITIONS = {
    "clean": ["clean", "snr30", "snr25", "snr20"],
    "train0": ["clean", "snr10", "snr0"],
    "train10": ["clean", "snr10", "snr0"],
}
NORM_CONTRASTS = [
    ("revin-base", "base", "revin"),
    ("revinsub-base", "base", "revinsub"),
    ("revin-revinsub", "revinsub", "revin"),
]


def seed_accuracy(record: dict, condition: str) -> float:
    return summarize_condition([record], condition, "draw")["accuracy_mean"]


def values_by_seed(records: dict[int, dict], condition: str) -> dict[int, float]:
    return {
        seed: seed_accuracy(record, condition)
        for seed, record in sorted(records.items())
        if condition == "clean" or condition in record["conditions"]
    }


def describe(values: dict[int, float]) -> dict:
    array = np.asarray(list(values.values()), dtype=float)
    interval = ci95(array)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "ci95": list(interval) if interval else None,
        "seeds": sorted(values),
        "values": {str(seed): float(value) for seed, value in values.items()},
    }


def paired_values(left: dict[int, float], right: dict[int, float]) -> tuple[list[float], list[float]]:
    seeds = sorted(set(left) & set(right))
    if len(seeds) < 2:
        raise ValueError("paired comparison requires at least two shared seeds")
    return [left[seed] for seed in seeds], [right[seed] for seed in seeds]


def mde80(left: dict[int, float], right: dict[int, float]) -> float:
    seeds = sorted(set(left) & set(right))
    delta = np.asarray([right[s] - left[s] for s in seeds], dtype=float)
    n = delta.size
    if n < 2:
        return float("nan")
    factor = float(st.t.ppf(0.975, n - 1) + st.t.ppf(0.80, n - 1))
    return factor * float(delta.std(ddof=1)) / np.sqrt(n)


def attention_table(results: dict) -> dict:
    out: dict[str, list[dict]] = {}
    for condition in ATTENTION_CONDITIONS:
        per_tag = {
            tag: values_by_seed(results[tag], condition)
            for tag in ATTENTION_TAGS
        }
        base = per_tag["b2"]
        rows = []
        for tag in ATTENTION_TAGS[1:]:
            left_values, right_values = paired_values(base, per_tag[tag])
            test = paired_test(left_values, right_values)
            test.update({
                "tag": tag,
                "condition": condition,
                "absolute": describe(per_tag[tag]),
                "delta_vs_base": describe(
                    {s: per_tag[tag][s] - base[s] for s in base}
                ),
                "mde80": mde80(base, per_tag[tag]),
            })
            rows.append(test)
        for row, adjusted in zip(rows, holm_adjust([r["p_raw"] for r in rows])):
            row["p_holm"] = adjusted
        out[condition] = rows
    out["base"] = {
        condition: describe(values_by_seed(results["b2"], condition))
        for condition in ATTENTION_CONDITIONS
    }
    return out


def normalization_table(results: dict) -> dict:
    out: dict = {"absolute": {}, "contrasts": {}}
    for group, tags in NORM_GROUPS.items():
        by_tag = {
            ("base" if tag == "b2" else tag.split("_")[1]): tag
            for tag in tags
        }
        out["absolute"][group] = {}
        out["contrasts"][group] = {}
        for condition in NORM_CONDITIONS[group]:
            per_model = {
                name: values_by_seed(results[tag], condition)
                for name, tag in by_tag.items()
            }
            out["absolute"][group][condition] = {
                name: describe(values) for name, values in per_model.items()
            }
            rows = []
            for label, left, right in NORM_CONTRASTS:
                left_values, right_values = paired_values(
                    per_model[left], per_model[right]
                )
                test = paired_test(left_values, right_values)
                test.update({
                    "contrast": label,
                    "condition": condition,
                    "left": left,
                    "right": right,
                    "mde80": mde80(per_model[left], per_model[right]),
                })
                rows.append(test)
            for row, adjusted in zip(
                rows, holm_adjust([r["p_raw"] for r in rows])
            ):
                row["p_holm"] = adjusted
            out["contrasts"][group][condition] = rows
    return out


def channel_probe_seeds(results: dict) -> dict:
    out = {}
    for condition in ATTENTION_CONDITIONS:
        base = values_by_seed(results["b2"], condition)
        full = values_by_seed(results["g3b_noCAfull"], condition)
        partial = values_by_seed(results["g3c_noCEonly"], condition)
        rows = []
        for seed in sorted(base):
            loss_full = base[seed] - full[seed]
            loss_partial = base[seed] - partial[seed]
            rows.append({
                "seed": seed,
                "base_accuracy": base[seed],
                "full_accuracy": full[seed],
                "partial_accuracy": partial[seed],
                "loss_all_channel": loss_full,
                "loss_asn_site_channel": loss_partial,
                "extra_loss_from_remaining_gates": loss_full - loss_partial,
            })
        out[condition] = rows
    return out


def confusion_table(results: dict) -> dict:
    out = {}
    for condition in ("clean", "snr20"):
        counts = np.zeros((15, 15), dtype=np.int64)
        for record in results["b2"].values():
            if condition != "clean" and condition not in record["conditions"]:
                continue
            summary = summarize_condition([record], condition, "draw")
            counts += summary["counts"]
        structure = error_structure(counts)
        out[condition] = {
            "counts": counts.tolist(),
            "structure": structure,
        }
    return out


def write_markdown(payload: dict, path: str) -> None:
    lines = [
        "# Paper tables (protocol v2)",
        "",
        f"- generated: {payload['generated_utc']}",
        f"- coverage: {payload['coverage']['present']}/"
        f"{payload['coverage']['expected']} formal runs",
        "",
        "## Attention probes",
        "",
        "| condition | tag | n | accuracy (%) | delta (pt) | 95% CI | p | p_Holm | MDE80 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for condition in ATTENTION_CONDITIONS:
        for row in payload["attention"][condition]:
            absolute = row["absolute"]
            lines.append(
                f"| {condition} | {row['tag']} | {absolute['n']} | "
                f"{absolute['mean'] * 100:.2f} | {row['mean_delta'] * 100:+.2f} | "
                f"[{row['ci_low'] * 100:+.2f}, {row['ci_high'] * 100:+.2f}] | "
                f"{row['p_raw']:.4g} | {row['p_holm']:.4g} | "
                f"{row['mde80'] * 100:.2f} |"
            )
    lines += [
        "",
        "## Normalization",
        "",
        "| group | condition | contrast | n | delta (pt) | 95% CI | p | p_Holm | MDE80 |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for group in NORM_GROUPS:
        for condition in NORM_CONDITIONS[group]:
            for row in payload["normalization"]["contrasts"][group][condition]:
                lines.append(
                    f"| {group} | {condition} | {row['contrast']} | {row['n']} | "
                    f"{row['mean_delta'] * 100:+.2f} | "
                    f"[{row['ci_low'] * 100:+.2f}, {row['ci_high'] * 100:+.2f}] | "
                    f"{row['p_raw']:.4g} | {row['p_holm']:.4g} | "
                    f"{row['mde80'] * 100:.2f} |"
                )
    lines += [
        "",
        "## Base error structure",
        "",
        "| condition | units | errors | accuracy (%) | adjacent | cross-family | baseline |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, entry in payload["confusion"].items():
        structure = entry["structure"]
        lines.append(
            f"| {condition} | {structure['units']} | {structure['errors']} | "
            f"{structure['accuracy'] * 100:.2f} | "
            f"{structure['adjacent_load_errors']} "
            f"({structure['adjacent_load_share'] * 100:.1f}%) | "
            f"{structure['cross_fault_family_errors']} "
            f"({structure['cross_fault_family_share'] * 100:.1f}%) | "
            f"{structure['baseline_errors']} "
            f"({structure['baseline_share'] * 100:.1f}%) |"
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", default="results/predictions")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--out-json", default="results/paper_tables.json")
    parser.add_argument("--out-md", default="results/paper_tables.md")
    args = parser.parse_args(argv)

    results = load_all(args.predictions_dir)
    verify_splits(results, args.splits_dir)
    coverage = check_coverage(results, None)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coverage": coverage,
        "attention": attention_table(results),
        "normalization": normalization_table(results),
        "channel_probe_seeds": channel_probe_seeds(results),
        "confusion": confusion_table(results),
    }
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    write_markdown(payload, args.out_md)
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
