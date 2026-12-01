# -*- coding: UTF-8 -*-
"""
diagnose.py —— 两个关键诊断，回答"为什么 noCA/noRA 零贡献"和"为什么 RevIN 在 clean 上有害"

诊断 A：幅值是不是判别线索？
  逐类统计每类 140 段的 std / mean。MFPT 15 类里 cls01-07 是同一故障(外圈)在 7 个负载下，
  它们的物理差别**主要就是冲击幅值**。若 std 随负载单调递增，说明幅值携带类别信息，
  RevIN 的 per-sample 归一化会把这条线索抹掉 —— 这正是 clean 上 -1.11 的机制。

诊断 B：注意力模块是否饱和？
  hook eca_conv / ca_conv / sa_conv，统计 sigmoid 后的权重分布。
  若均值≈0.5 且 std<0.01（权重近似常数），模块等价于恒等映射，
  删掉当然没差别 —— 这就解释了 noCA/noRA 的 p>0.38。

用法：
  python diagnose.py --data ./mfpt15c/files_list.txt --ckpt trained_models/b2_seed0.pth
  python diagnose.py --data ./mfpt15c/files_list.txt                      # 只看数据，不看权重
"""
import argparse
import numpy as np
import torch
from train_gpu import MFPT15CFromList
from networks import MRASNN, TimeStep


LOAD_NAMES = ["baseline_1(270lbs)", "out25", "out50", "out100", "out150", "out200",
              "out250", "out300", "in0", "in50", "in100", "in150", "in200", "in250", "in300"]


def part_a(files, per_class=40):
    print("=" * 72)
    print("诊断 A：逐类幅值与类别标签的关系")
    print("=" * 72)
    ds = MFPT15CFromList(files, num_samples=140)
    labels = np.array([ds[i]["label"] for i in range(len(ds))])
    idx_by_cls = {c: np.where(labels == c)[0] for c in range(15)}

    rows = []
    for c in range(15):
        ids = idx_by_cls[c][:per_class]
        stds = np.array([ds[i]["data"].std().item() for i in ids])
        means = np.array([ds[i]["data"].mean().item() for i in ids])
        rows.append((c, LOAD_NAMES[c], stds.mean(), stds.std(), means.mean()))

    print(f"{'cls':>3} {'名称':16s} {'std均值':>10} {'std类内差':>10} {'mean':>10}")
    for c, nm, s, ss, mn in rows:
        print(f"{c:3d} {nm:16s} {s:10.4f} {ss:10.4f} {mn:10.4f}")

    # 外圈 7 个负载（cls01-07）的 std 是否随负载单调
    outer = np.array([rows[i][2] for i in range(1, 8)])
    inner = np.array([rows[i][2] for i in range(8, 15)])
    print(f"\n外圈 25→300 lbs 的 std：{np.array2string(outer, precision=3)}")
    print(f"内圈 0→300 lbs 的 std：{np.array2string(inner, precision=3)}")
    mono_o = np.all(np.diff(outer) > 0)
    mono_i = np.all(np.diff(inner) > 0)
    print(f"  外圈单调递增？{mono_o}   内圈单调递增？{mono_i}")
    ratio = outer.max() / max(outer.min(), 1e-9)
    print(f"  外圈 std 最大/最小 = {ratio:.2f} 倍（>1.5 说明幅值跨度大，类别可借此区分）")

    allstd = np.array([r[2] for r in rows])
    between = allstd.std()
    within = np.mean([r[3] for r in rows])
    print(f"\n  ★ 类间 std 分散度 {between:.4f} vs 类内 std 分散度 {within:.4f}"
          f"  → 类间/类内 = {between/max(within,1e-9):.2f}")
    print("    若该比值明显 >1，说明幅值本身就能区分类别，per-sample 归一化会摧毁它。")
    return rows


def part_b(files, ckpt, bs=16, n_batch=6):
    print("\n" + "=" * 72)
    print("诊断 B：注意力模块的权重分布（是否饱和）")
    print("=" * 72)
    if not ckpt:
        print("  未提供 --ckpt，跳过（随机初始化下的权重分布无意义）")
        return

    net = MRASNN()
    ck = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(ck["model"])
    net.eval()

    rec = {}

    def hook(name):
        def f(m, i, o):
            rec.setdefault(name, []).append(o.detach().flatten())
        return f

    net.eca_conv.register_forward_hook(hook("eca"))
    for n, m in net.named_modules():
        if n.endswith("ca_conv"):
            m.register_forward_hook(hook(n))
        elif n.endswith("sa_conv"):
            m.register_forward_hook(hook(n))

    ds = MFPT15CFromList(files, num_samples=140)
    tl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False)
    for bi, b in enumerate(tl):
        if bi >= n_batch:
            break
        x = b["data"].float()
        rep = torch.zeros((TimeStep * x.shape[0], x.shape[1]))
        for t in range(TimeStep):
            rep[t * x.shape[0]:(t + 1) * x.shape[0]] = x
        with torch.no_grad():
            net(rep)

    print(f"{'模块':30s} {'w均值':>8} {'w标准差':>9} {'w最小':>8} {'w最大':>8} {'饱和比例':>9}")
    for k, vs in rec.items():
        w = torch.sigmoid(torch.cat(vs))
        sat = float(((w - 0.5).abs() < 0.01).float().mean())
        print(f"{k:30s} {w.mean():8.4f} {w.std():9.5f} {w.min():8.4f} {w.max():8.4f} {sat:9.2%}")
    print("\n判据：若某模块 w 标准差 < 0.01 且饱和比例 > 50%，该模块≈恒等映射，"
          "删掉它当然没有差别（noCA/noRA 的 p>0.38 由此解释）。")
    print("      反之若 w 在 0.3~0.7 之间充分分散，说明模块在工作，零贡献就只能归因于小样本/划分。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./mfpt15c/files_list.txt")
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()
    files = [l.strip() for l in open(a.data, encoding="utf-8") if l.strip()]
    part_a(files)
    part_b(files, a.ckpt)
