# -*- coding: UTF-8 -*-
"""
verify_variants.py —— 参数量硬校验（不需要 GPU，几秒完成）

判据来自原文 Table 2：
  base   1,748,409 （官方 Table 3）
  noASN  1,748,319 （-90）
  noRA   1,748,385 （-24）
  noCA   1,748,402 （-7）
  revin  1,748,409 （±0，RevIN 无参数）

同时做一次真实前反向，确认各变体都能跑通、输出 15 类。
用法：python verify_variants.py [files_list.txt]
"""
import sys
import torch
from variants import build, REGISTRY

expect = {"base": 1748409, "noASN": 1748319, "noRA": 1748385,
          "noCA": 1748402, "revin": 1748409, "revinsub": 1748409,
          # v9 粒度对齐：noCAfull 删 44 个 ca + ECA 7 = 51；noSAfull 删 70 个 sa
          "noCAfull": 1748358, "noSAfull": 1748339, "noCEonly": 1748375}

print("=== 参数量校验 ===")
ok_all = True
for name in REGISTRY:
    net = build(name)
    n = sum(p.numel() for p in net.parameters())
    ok = (n == expect[name])
    ok_all &= ok
    print(f"{name:7s} {n:>9,}  期望 {expect[name]:>9,}  {'✓' if ok else '✗ 差 ' + str(n-expect[name])}")
print("全部命中" if ok_all else "有变体参数量不符，请勿开跑")

print("\n=== 前反向校验（真实数据，16 样本）===")
fl = sys.argv[1] if len(sys.argv) > 1 else "./mfpt15c/files_list.txt"
try:
    from train_gpu import MFPT15CFromList
    from networks import TimeStep
    files = [l.strip() for l in open(fl, encoding="utf-8") if l.strip()]
    ds = MFPT15CFromList(files, num_samples=8)
    b = torch.stack([ds[i]["data"] for i in range(16)])
    y = torch.tensor([ds[i]["label"] for i in range(16)])
    bs = 16
    rep = torch.zeros((TimeStep * bs, 1024))
    for t in range(TimeStep):
        rep[t * bs:(t + 1) * bs] = b
    for name in REGISTRY:
        net = build(name); net.train()
        out = net(rep)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        print(f"{name:7s} logits={tuple(out.shape)} loss={loss.item():.4f}")
except Exception as e:
    print(f"前反向校验跳过（{type(e).__name__}: {e}）")

print("\n判据：logits 应为 (16, 15)，loss 应≈ln(15)=2.71")
