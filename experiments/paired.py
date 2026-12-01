# -*- coding: UTF-8 -*-
"""
paired.py —— 同 seed 配对检验（回答"某变体到底有没有真的变差"）

为什么需要它：
  独立两样本检验把"随机划分差异"算进噪声，功率很低
  （实测 σ≈0.8 时，5 seeds 检出 1 点差异的功率只有 0.41）。
  而同 seed 的两个变体用的是**同一份 train/test 划分、同一个初始化**，
  差异可以逐 seed 相减，划分噪声被消掉，功率大幅提升。

用法：
  python paired.py results --a b2 --b g4_revin
  python paired.py results --a b2 --b g3_noCA --metrics clean
  python paired.py results --a g5_base_tr0 --b g5_revin_tr0 --metrics clean snr0

输出：每个指标一行，含 n 对、平均配对差、t、p、95%CI、结论。
"""
import os, sys, glob, json, re, argparse
import numpy as np
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_protocol import (
    ProtocolViolation,
    holm_adjust,
    load_results,
    metric_value,
    paired_test,
)


def load(d, tag):
    return load_results(d).get(tag, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="results")
    ap.add_argument("--a", required=True, help="基线 tag（如 b2）")
    ap.add_argument("--b", required=True, help="对比 tag（如 g4_revin）")
    ap.add_argument("--metrics", nargs="+", default=None)
    args = ap.parse_args()

    try:
        all_results = load_results(args.dir)
    except (FileNotFoundError, ProtocolViolation, ValueError) as exc:
        print(f"拒绝配对检验：{exc}")
        return 2
    A, B = all_results.get(args.a), all_results.get(args.b)
    if A is None or B is None:
        print(f"找不到 tag：{args.a if A is None else args.b}")
        return 2
    common = sorted(set(A) & set(B))
    if not common:
        print(f"两个 tag 没有共同 seed（{args.a}: {sorted(A)} | {args.b}: {sorted(B)}）")
        return

    metrics = args.metrics
    if metrics is None:
        metrics = []
        for k in ("clean",) + tuple(sorted({k for r in B.values() for k in r
                                            if re.fullmatch(r"snr\d+", k)},
                                           key=lambda x: -int(x[3:]))):
            if any(k in B[s] and k in A[s] for s in common):
                metrics.append(k)

    print(f"配对对比：{args.a}  vs  {args.b}  (protocol=v2_train_val_test)")
    print(f"共同 seed：{common}（n={len(common)}）\n")
    print(f"{'指标':8s} {'A均值':>8s} {'B均值':>8s} {'Δ(配对)':>9s} {'sd_Δ':>7s} "
          f"{'t':>7s} {'p_raw':>8s} {'p_Holm':>8s}  95%CI of Δ        结论")

    rows = []
    for k in metrics:
        a = np.array([A[s][k] for s in common], dtype=float)
        b = np.array([B[s][k] for s in common], dtype=float)
        row = paired_test(a, b)
        row["metric"] = k
        rows.append(row)

    adjusted = holm_adjust([row["p_raw"] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        if p_holm < 0.05:
            verdict = "B 显著更好" if row["mean_delta"] > 0 else "**B 显著更差**"
        else:
            verdict = "无显著差异"
        print(
            f"{row['metric']:8s} {row['mean_a']:8.2f} {row['mean_b']:8.2f} "
            f"{row['mean_delta']:+9.2f} {row['sd_delta']:7.2f} "
            f"{row['t']:7.2f} {row['p_raw']:8.4f} {p_holm:8.4f} "
            f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]  {verdict}"
        )

    print("\n判据：p<0.05 才算差异成立；|Δ| 小于 0.5 点即使显著也缺乏实际意义。")
    print("若 n 不一致或无共同 seed，本工具会直接拒答 —— 那不是配对检验。")


if __name__ == "__main__":
    sys.exit(main())
