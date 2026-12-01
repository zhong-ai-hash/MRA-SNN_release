# -*- coding: UTF-8 -*-
"""Produce the paper statistics tables from strict v2 results."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_protocol import (
    ProtocolViolation,
    discover_metrics,
    holm_adjust,
    load_results,
    metric_value,
    paired_test,
    summarize,
)


PAIRS = [
    ("b2", "g3_noASN"),
    ("b2", "g3_noCA"),
    ("b2", "g3_noRA"),
    ("b2", "g3c_noCEonly"),
    ("b2", "g3b_noCAfull"),
    ("b2", "g3b_noSAfull"),
    ("b2", "g4_revin"),
    ("b2", "g4b_revinsub"),
    ("g5_base_tr0", "g5_revin_tr0"),
    ("g5_base_tr0", "g5_revinsub_tr0"),
    ("g5_revin_tr0", "g5_revinsub_tr0"),
    ("g5_base_tr10", "g5_revin_tr10"),
    ("g5_base_tr10", "g5_revinsub_tr10"),
    ("g5_revin_tr10", "g5_revinsub_tr10"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="")
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        results = load_results(args.results_dir)
    except (FileNotFoundError, ProtocolViolation, ValueError) as exc:
        print(f"拒绝生成表格：{exc}")
        return 2

    lines: list[str] = []
    split_ids = sorted({str(row["split_id"]) for rows in results.values()
                        for row in rows.values()})
    lines.append("# v2 statistics")
    lines.append("")
    lines.append(f"- protocol: `v2_train_val_test`")
    lines.append(f"- result files: {sum(len(rows) for rows in results.values())}")
    lines.append(f"- distinct split_ids: {len(split_ids)}")
    lines.append("")

    lines.append("## Absolute accuracy")
    lines.append("")
    lines.append("| tag | variant | n | clean | 30 dB | 25 dB | 20 dB | 10 dB | 0 dB | params |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in sorted(results):
        rows = results[tag]
        cells = []
        for metric in ("clean", "snr30", "snr25", "snr20", "snr10", "snr0"):
            values = [metric_value(row, metric) for row in rows.values()]
            values = [value for value in values if value is not None]
            if values:
                mean, sd, _ = summarize(values)
                cells.append(f"{mean:.2f}±{sd:.2f}")
            else:
                cells.append("—")
        variant = str(next(iter(rows.values())).get("variant", "-"))
        params = int(next(iter(rows.values())).get("params", 0))
        lines.append(
            f"| {tag} | {variant} | {len(rows)} | "
            + " | ".join(cells)
            + f" | {params:,} |"
        )

    lines.append("")
    lines.append("## Paired contrasts")
    lines.append("")
    lines.append(
        "Δ = B − A on the same seed. `p_Holm` is corrected across the "
        "available metrics within each pair."
    )
    lines.append("")
    lines.append(
        "| A | B | metric | n | mean_A | mean_B | Δ | sd_Δ | t | p_raw | p_Holm | 95% CI |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for left_tag, right_tag in PAIRS:
        if left_tag not in results or right_tag not in results:
            continue
        left = results[left_tag]
        right = results[right_tag]
        common = sorted(set(left) & set(right))
        if len(common) < 2:
            continue
        available = [
            metric for metric in discover_metrics(results)
            if all(metric_value(left[seed], metric) is not None
                   and metric_value(right[seed], metric) is not None
                   for seed in common)
        ]
        pair_rows = []
        for metric in available:
            row = paired_test(
                [metric_value(left[seed], metric) for seed in common],
                [metric_value(right[seed], metric) for seed in common],
            )
            row["metric"] = metric
            pair_rows.append(row)
        adjusted = holm_adjust([row["p_raw"] for row in pair_rows])
        for row, p_holm in zip(pair_rows, adjusted):
            lines.append(
                f"| {left_tag} | {right_tag} | {row['metric']} | {row['n']} | "
                f"{row['mean_a']:.2f} | {row['mean_b']:.2f} | "
                f"{row['mean_delta']:+.2f} | {row['sd_delta']:.2f} | "
                f"{row['t']:.2f} | {row['p_raw']:.4g} | {p_holm:.4g} | "
                f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] |"
            )

    lines.append("")
    lines.append(
        "A non-significant contrast is insufficient evidence, not evidence of zero."
    )
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
