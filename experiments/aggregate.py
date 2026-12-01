# -*- coding: UTF-8 -*-
"""
aggregate.py —— 扫 results/*.json 汇总 mean±std，自动打 G2/G3/G4/G5 判据

v6 相对 v5 的三处修正（都是口径问题，不是功能问题）：
  1. 指标键动态发现：不再写死 clean/snr30/snr25/snr20。
     原来 G5 用 --test-snr 10 0，结果存在 snr10/snr0，被写死的 KEYS 吞成 "—"，
     双因子的核心数字全表不可见。
  2. 标准差改 ddof=1（样本标准差）。原来 np.std 默认 ddof=0，
     b2 显示 93.27±0.74，而原文 ±0.82 是 ddof=1 口径，两者不可比。
  3. G4 不再只看 clean，同时列出噪声域；G5 单独成表；种子数不一致时给警告。

用法：
  python aggregate.py results --g2-tag b2
"""
import os, sys, json, glob, argparse, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_protocol import (
    ProtocolViolation,
    ci95 as protocol_ci95,
    holm_adjust,
    load_results,
    metric_value,
    paired_test,
)

# 原文基准（KDD 2025, Table 1/2/5；DOI 10.1145/3711896.3737160）
PAPER = {
    "MRA-SNN":   {"clean": (94.57, 0.82), "snr30": 93.67, "snr25": 93.48, "snr20": 91.13},
    "w/o ASN":   {"clean": (91.49, 0.69)},
    "w/o RA":    {"clean": (93.27, 0.29)},
    "w/o CA":    {"clean": (92.98, 1.19)},
    "ResNet(noise)": {"snr30": 86.63, "snr25": 86.02, "snr20": 80.67},
}
PARAM_EXPECT = {"base": 1748409, "noASN": 1748319, "noRA": 1748385,
                "noCA": 1748402, "revin": 1748409, "revinsub": 1748409,
                "noCAfull": 1748358, "noSAfull": 1748339, "noCEonly": 1748375}
TOL = 1.5
def stats(vals):
    a = np.asarray(vals, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    return float(a.mean()), sd, n


def ci95(vals):
    return protocol_ci95(vals)


def discover_keys(rows):
    ks = []
    if any("clean" in r for rs in rows.values() for r in rs):
        ks.append("clean")
    snrs = set()
    for rs in rows.values():
        for r in rs:
            for k in r.keys():
                m = re.fullmatch(r"snr(\d+)", k)
                if m:
                    snrs.add(int(m.group(1)))
    ks += [f"snr{s}" for s in sorted(snrs, reverse=True)]
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="results")
    ap.add_argument("--g2-tag", default="")
    a = ap.parse_args()

    try:
        loaded = load_results(a.dir)
    except (FileNotFoundError, ProtocolViolation, ValueError) as exc:
        print(f"拒绝汇总：{exc}")
        return 2
    rows = {
        tag: [by_seed[seed] for seed in sorted(by_seed)]
        for tag, by_seed in loaded.items()
    }
    files = sorted(glob.glob(os.path.join(a.dir, "*.json")))

    KEYS = discover_keys(rows)
    split_ids = sorted({str(r["split_id"]) for rs in rows.values() for r in rs})
    print(
        f"共 {len(files)} 个 v2 结果文件，{len(rows)} 个 tag，指标列 {KEYS}"
        f"（std 用 ddof=1；split_id={','.join(split_ids)}）\n"
    )

    md = ["| tag | variant | seeds | " + " | ".join(KEYS) + " | 耗时/轮 | params |",
          "|---|---|---|" + "---|" * len(KEYS) + "---|---|"]
    csv = ["tag,variant,n_seeds," + ",".join(f"{k}_mean,{k}_std" for k in KEYS) + ",params"]

    for tag, rs in sorted(rows.items()):
        cells, csvc = [], []
        for k in KEYS:
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                m, s, _ = stats(vals)
                cells.append(f"{m:.2f}±{s:.2f}")
                csvc += [f"{m:.2f}", f"{s:.2f}"]
            else:
                cells.append("—"); csvc += ["", ""]
        spe = np.mean([r["secs_per_epoch"] for r in rs if "secs_per_epoch" in r] or [0])
        par = rs[0].get("params", 0)
        var = rs[0].get("variant", "-")
        md.append(f"| {tag} | {var} | {len(rs)} | " + " | ".join(cells)
                  + f" | {spe:.1f}s | {par:,} |")
        csv.append(f"{tag},{var},{len(rs)}," + ",".join(csvc) + f",{par}")

    print("\n".join(md))

    # ---------- G2 ----------
    def pick_base(rows):
        if "b2" in rows:
            return "b2"
        cands = [t for t, rs in rows.items()
                 if rs[0].get("variant") in (None, "-", "base")]
        return max(cands, key=lambda t: len(rows[t])) if cands else sorted(rows)[0]

    g2 = a.g2_tag or pick_base(rows)
    base_mean = None
    if g2 in rows:
        vals = [metric_value(r, "clean") for r in rows[g2]]
        vals = [value for value in vals if value is not None]
        if vals:
            m, s, n = stats(vals)
            base_mean = m
            diff = m - PAPER["MRA-SNN"]["clean"][0]
            ok = abs(diff) <= TOL
            print(f"\n【G2 复现验收】tag={g2} n={n}: 我们 {m:.2f}±{s:.2f}%  "
                  f"vs 原文 94.57±0.82%  差 {diff:+.2f} → {'PASS' if ok else 'FAIL'}（判据 |差|≤{TOL}）")
            c = ci95(vals)
            if c:
                print(f"  95%CI [{c[0]:.2f}, {c[1]:.2f}]，原文 94.57 "
                      f"{'落在区间内' if c[0] <= 94.57 <= c[1] else '在区间外'}")

    # ---------- G3 ----------
    g3map = {"g3_noASN": ("w/o ASN", "noASN", 91.49, 0.69),
             "g3_noRA": ("w/o RA", "noRA", 93.27, 0.29),
             "g3_noCA": ("w/o CA", "noCA", 92.98, 1.19),
             "g3b_noCAfull": ("w/o CA(全)", "noCAfull", 92.98, 1.19),
             "g3b_noSAfull": ("w/o SA(全)", "noSAfull", 93.27, 0.29),
             "g3c_noCEonly": ("w/o CA(enc/sn/ASN)", "noCEonly", None, None)}
    hit = [t for t in g3map if t in rows]
    if hit:
        print("\n【G3 消融对照】")
        for t in hit:
            name, var, pm, ps = g3map[t]
            vals = [metric_value(r, "clean") for r in rows[t]]
            vals = [value for value in vals if value is not None]
            if not vals:
                continue
            m, s, n = stats(vals)
            par = rows[t][0].get("params", 0)
            flag = "✓" if par == PARAM_EXPECT[var] else f"✗ 期望{PARAM_EXPECT[var]:,}"
            d_base = (m - base_mean) if base_mean else float("nan")
            if pm is None:
                print(f"  {t:14s} {m:.2f}±{s:.2f}(n={n}) | 原文 —（无对应变体） | "
                      f"相对本基线 {d_base:+.2f} | params {par:,} {flag}")
            else:
                print(f"  {t:14s} {m:.2f}±{s:.2f}(n={n}) | 原文 {pm:.2f}±{ps:.2f} | "
                      f"对原文 {m-pm:+.2f} | 相对本基线 {d_base:+.2f} | params {par:,} {flag}")

    # ---------- G4（覆盖所有缝合变体） ----------
    g4s = [t for t in rows if re.match(r"g4[b]?_", t) and t != g2]
    if g4s and g2 in rows:
        print("\n【G4 缝合变体】相对基线 " + g2)
        for t in sorted(g4s):
            rv = [metric_value(r, "clean") for r in rows[t]]
            rv = [value for value in rv if value is not None]
            if not rv:
                continue
            m, s, n = stats(rv)
            line = f"  {t:16s} clean {m:.2f}±{s:.2f}(n={n})  Δ {m-base_mean:+.2f}"
            for k in ("snr30", "snr25", "snr20"):
                a1 = [metric_value(r, k) for r in rows[t]]
                a2 = [metric_value(r, k) for r in rows[g2]]
                a1 = [value for value in a1 if value is not None]
                a2 = [value for value in a2 if value is not None]
                if a1 and a2:
                    line += f" | {k} Δ {np.mean(a1)-np.mean(a2):+.2f}"
            print(line)
            par_r = rows[t][0].get("params", 0)
            par_b = rows[g2][0].get("params", 0)
            print(f"  {'':16s} params {par_r:,} vs {par_b:,}  Δ{(par_r-par_b)/par_b*100:+.2f}%（闸门 +10%）")
            nb = len(rows[g2])
            if nb != n:
                print(f"  {'':16s} ⚠ 种子数不一致（基线 {nb} vs 该变体 {n}）→ 必须 paired.py")
            common = sorted(set(loaded[g2]) & set(loaded[t]))
            pair_metrics = [
                key for key in ("clean", "snr30", "snr25", "snr20")
                if all(metric_value(loaded[g2][seed], key) is not None
                       and metric_value(loaded[t][seed], key) is not None
                       for seed in common)
            ]
            if len(common) >= 2 and pair_metrics:
                pair_rows = [
                    paired_test(
                        [metric_value(loaded[g2][seed], key) for seed in common],
                        [metric_value(loaded[t][seed], key) for seed in common],
                    )
                    for key in pair_metrics
                ]
                adjusted = holm_adjust([row["p_raw"] for row in pair_rows])
                cells = []
                for key, row, p_holm in zip(pair_metrics, pair_rows, adjusted):
                    cells.append(
                        f"{key} {row['mean_delta']:+.2f} "
                        f"(p={row['p_raw']:.4g}, Holm={p_holm:.4g})"
                    )
                print(f"  {'':16s} paired: " + "; ".join(cells))

    # ---------- G5 ----------
    g5 = [t for t in rows if re.fullmatch(r"g5_(base|revin)_tr\d+", t)]
    if g5:
        print("\n【G5 双因子】训练加噪 → 测试")
        for tr in sorted({re.search(r"tr(\d+)", t).group(1) for t in g5}, key=int):
            parts = []
            for mdl in ("base", "revin", "revinsub"):
                t = f"g5_{mdl}_tr{tr}"
                if t not in rows:
                    continue
                rs = rows[t]
                ks = ["clean"] + ([f"snr{tr}"] if f"snr{tr}" in KEYS else [])
                cells = []
                for k in ks:
                    vals = [metric_value(r, k) for r in rs]
                    vals = [value for value in vals if value is not None]
                    if vals:
                        cells.append(f"{k}={np.mean(vals):.2f}±{stats(vals)[1]:.2f}")
                    else:
                        cells.append(f"{k}=—")
                parts.append(f"{mdl}(n={len(rs)}): " + "  ".join(cells))
            print(f"  train-snr={tr}dB  |  " + "   ||   ".join(parts))

    with open(os.path.join(a.dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.dir, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(csv) + "\n")
    print(f"\n已写 {a.dir}/summary.md 与 {a.dir}/summary.csv")


if __name__ == "__main__":
    sys.exit(main())
