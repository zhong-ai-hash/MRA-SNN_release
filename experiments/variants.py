# -*- coding: UTF-8 -*-
"""
variants.py —— MRA-SNN 的消融变体与 RevIN 缝合版（供 G3/G4 使用）

设计原则：
  1. networks.py 保持官方原样不动（可追溯、可 diff），本文件只做"复制+开关"
  2. 每个变体的参数量必须命中原文 Table 2，这是实现正确性的硬校验：
       base   1,748,409   （官方）
       noASN  1,748,319   （-90，ASN 的 attention conv 参数总和）
       noRA   1,748,385   （-24，两个 AttBlock 里的 ca_conv+sa_conv）
       noCA   1,748,402   （-7，eca_conv 的 7 个权重）
       revin  1,748,409   （±0，RevIN 无参数）
     粒度对齐用（本包 v9 新增，用于检验"消融太细导致测不出"的假设）：
       noCAfull 1,748,358 （-51 = 全部 44 个 ca_conv + ECA 7）
       noSAfull 1,748,339 （-70 = 全部 70 个 sa_conv）
       noCEonly 1,748,375 （-34 = 编码器 9 + sn 5 + block 内 ASN 20 的 ca_conv；保留 block 残差 ca 与 ECA）
     注：全部注意力参数 = 90（ASN 内）+ 24（AttBlock 残差注意力）+ 7（ECA）= 121
     运行 python verify_variants.py 可一次核对全部。

用法：
  from variants import build
  net = build("revin")   # base / noASN / noRA / noCA / revin

RevIN 说明（Reversible Instance Normalization, ICLR 2022）：
  - 对每个样本的整段波形做"零均值单位方差"归一化，剥离负载引起的幅值/偏移差异
  - 插入位置：spike 编码之前（模拟域）。放在二值化之后会破坏脉冲发放率，绝不能那样用
  - affine=False → 零参数，参数量不变
  - 本任务是分类，只用归一化侧；还原侧（reverse）仅为接口完整性保留，
    时序预测/重建任务才需要还原
"""
import torch
import torch.nn as nn
from math import log
from functools import partial

from networks import Vth, TimeStep, tau, spikefunc, ASN, LIF, BLock_Layer


class RevIN(nn.Module):
    """按样本做实例归一化，两种模式：

    mode="full" : (x-mean)/std   —— 同时抹掉幅值与偏移（标准 RevIN）
    mode="sub"  :  x-mean        —— 只去偏移，保留幅值尺度（用于拆解"减均值"与"除std"各自的贡献）
    """

    def __init__(self, eps=1e-5, affine=False, mode="full"):
        super(RevIN, self).__init__()
        self.eps = eps
        self.affine = affine
        self.mode = mode
        if affine:
            self.gamma = nn.Parameter(torch.ones(1))
            self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: [N, L]，N = TimeStep*B（同一 batch 被复制 TimeStep 份，内容相同）
        mean = x.mean(dim=1, keepdim=True)
        if self.mode == "sub":
            x_n = x - mean
        else:
            std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
            x_n = (x - mean) / std
        if self.affine:
            x_n = x_n * self.gamma + self.beta
        return x_n

    @staticmethod
    def reverse(x_n, mean, std):
        """还原（分类任务不需要，保留接口）"""
        return x_n * std + mean


class ASNV(nn.Module):
    """ASN 的可开关版本：use_ca / use_sa 分别控制通道注意力与空间注意力。

    仅此两处开关，其余（tau 泄漏、Vth 阈值、TimeStep 循环、残差电位减法）与
    networks.ASN 完全一致，用来做"消融粒度"对照（见 PROGRESS.md §4.12）。
    原始实现是 weight = sigmoid(ca_w * sa_w)（先乘再过一个 sigmoid，广播到 [bs,1,L]）。
    """

    def __init__(self, channel=64, use_ca=True, use_sa=True):
        super(ASNV, self).__init__()
        self.use_ca, self.use_sa = use_ca, use_sa
        t = int(abs((log(channel, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool1d(1)
        if use_ca:
            self.ca_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=k,
                                     padding=int(k / 2), stride=1, bias=False)
        if use_sa:
            self.sa_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=7,
                                     padding=3, stride=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        bs = int(x.shape[0] / TimeStep)
        u = torch.zeros((bs,) + x.shape[1:], device=x.device)
        o = torch.zeros(x.shape, device=x.device)
        for t in range(TimeStep):
            xt = x[t * bs:(t + 1) * bs, ...]
            if self.use_ca and self.use_sa:
                ca_w = self.ca_conv(self.pool(xt).transpose(-1, -2)).transpose(-1, -2)
                sa_w = self.sa_conv(torch.mean(xt, dim=1, keepdim=True))
                weight = self.sigmoid(ca_w * sa_w)
            elif self.use_ca:
                ca_w = self.ca_conv(self.pool(xt).transpose(-1, -2)).transpose(-1, -2)
                weight = self.sigmoid(ca_w).expand(bs, xt.shape[1], xt.shape[2])
            elif self.use_sa:
                sa_w = self.sa_conv(torch.mean(xt, dim=1, keepdim=True))
                weight = self.sigmoid(sa_w)
            else:
                raise RuntimeError("ASNV 至少要保留一种注意力；全删请用 noASN（换 LIF）")
            u = tau * u + weight * xt
            spike = spikefunc(u)
            u = u - spike
            o[t * bs:(t + 1) * bs, ...] = spike
        return o


class AttBlockV(nn.Module):
    """AttSpikingBasicBlock 的可开关版本：ra=False 时去掉残差注意力（对应 w/o RA）"""
    expansion = 1

    def __init__(self, in_planes, planes, stride, ra=True, asn=True, asn_ca=True, asn_sa=True):
        super(AttBlockV, self).__init__()
        self.ra = ra
        spike_cls = (partial(ASNV, use_ca=asn_ca, use_sa=asn_sa) if asn
                     else (lambda channel: LIF()))
        self.conv1 = nn.Conv1d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.spike_func = spike_cls(channel=planes)
        self.spike_func2 = spike_cls(channel=planes)
        self.shortcut = nn.Sequential()

        self.ra_ca = ra in (True, "ca_only")
        self.ra_sa = ra in (True, "sa_only")
        if ra:
            t = int(abs((log(planes, 2) + 1) / 2))
            k = t if t % 2 else t + 1
            self.pool = nn.AdaptiveAvgPool1d(1)
            if self.ra_ca:
                self.ca_conv = nn.Conv1d(1, 1, k, padding=int(k / 2), bias=False)
            if self.ra_sa:
                self.sa_conv = nn.Conv1d(1, 1, 7, padding=3, bias=False)
            self.sigmoid = nn.Sigmoid()

        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x):
        out = self.spike_func(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.ra_ca:
            tmp = self.pool(out).transpose(-1, -2)
            out = out * self.sigmoid(self.ca_conv(tmp).transpose(-1, -2))
        if self.ra_sa:
            out = out * self.sigmoid(self.sa_conv(torch.mean(out, dim=1, keepdim=True)))

        out += self.shortcut(x)
        out = self.spike_func2(out)
        return out


class MRASNNV(nn.Module):
    """MRA-SNN 可配置版

    asn   : True 用 ASN（注意力脉冲神经元） / False 换 LIF（w/o ASN）
    ra    : False 去掉 AttBlock 的整个残差注意力（w/o RA）；"ca_only"=只留 ca、"sa_only"=只留 sa
    ca    : False 去掉多尺度拼接后的 ECA 通道注意力（w/o CA）
    asn_ca/asn_sa : 控制 ASN 内部的通道/空间注意力（"ca_only"/"sa_only" 时由 MRASNNV 自动推导）
    revin : True 在 spike 编码前加 RevIN
    """

    def __init__(self, asn=True, ra=True, ca=True, revin=False, asn_ca=True, asn_sa=True,
                 asn_ca_enc=None):
        super(MRASNNV, self).__init__()
        self.use_ca = ca
        # asn_ca_enc 只控制"编码器三支 + sn"的通道注意力；asn_ca 控制 block 内 ASN 的
        # 两者分开是为了 noCEonly（只删编码器/SN 的通道注意力，保留 block 侧与 ECA）
        asn_ca_enc = asn_ca if asn_ca_enc is None else asn_ca_enc
        if revin is True:
            revin = "full"
        self.revin = RevIN(eps=1e-5, affine=False, mode=revin) if revin else None
        spike_cls = (partial(ASNV, use_ca=asn_ca, use_sa=asn_sa) if asn
                     else (lambda channel: LIF()))
        spike_cls_enc = (partial(ASNV, use_ca=asn_ca_enc, use_sa=asn_sa) if asn
                         else (lambda channel: LIF()))

        self.coding3 = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, 1), nn.BatchNorm1d(32), spike_cls_enc(channel=32),
            nn.AvgPool1d(2), nn.Conv1d(32, 64, 3, 1, 1), nn.BatchNorm1d(64))
        self.coding5 = nn.Sequential(
            nn.Conv1d(1, 32, 5, 1, 2), nn.BatchNorm1d(32), spike_cls_enc(channel=32),
            nn.AvgPool1d(2), nn.Conv1d(32, 64, 5, 1, 2), nn.BatchNorm1d(64))
        self.coding7 = nn.Sequential(
            nn.Conv1d(1, 32, 7, 1, 3), nn.BatchNorm1d(32), spike_cls_enc(channel=32),
            nn.AvgPool1d(2), nn.Conv1d(32, 64, 7, 1, 3), nn.BatchNorm1d(64))

        self.sn = spike_cls_enc(channel=192)
        blk = partial(AttBlockV, ra=ra, asn=asn, asn_ca=asn_ca, asn_sa=asn_sa)
        self.layer2 = BLock_Layer(blk, 192, 256, 1, True)
        self.layer3 = BLock_Layer(blk, 256, 512, 1, True)
        self.adpool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(512, 15, bias=False)

        if ca:
            self.eca_conv = nn.Conv1d(1, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        # x: [TimeStep*B, 1024]
        if self.revin is not None:
            x = self.revin(x)

        o3 = self.coding3(x.unsqueeze(1))
        o5 = self.coding5(x.unsqueeze(1))
        o7 = self.coding7(x.unsqueeze(1))
        x = torch.cat((o3, o5, o7), dim=1)

        if self.use_ca:
            y = self.adpool(x)
            y = self.eca_conv(y.transpose(-1, -2)).transpose(-1, -2)
            y = torch.sigmoid(y)
            x = x * y.expand_as(x)

        out = self.sn(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.adpool(out).view(out.shape[0], -1)
        out = self.classifier(out)

        bs = int(out.shape[0] / TimeStep)
        o = torch.zeros((bs,) + out.shape[1:], device=out.device)
        for t in range(TimeStep):
            o += out[t * bs:(t + 1) * bs, ...]
        o /= TimeStep
        return o


REGISTRY = {
    "base":  dict(asn=True,  ra=True,  ca=True,  revin=False),
    "noASN": dict(asn=False, ra=True,  ca=True,  revin=False),
    "noRA":  dict(asn=True,  ra=False, ca=True,  revin=False),
    "noCA":  dict(asn=True,  ra=True,  ca=False, revin=False),
    "revin": dict(asn=True,  ra=True,  ca=True,  revin="full"),
    "revinsub": dict(asn=True, ra=True, ca=True, revin="sub"),
    # —— v9：消融粒度对齐（全部通道 / 全部空间注意力）——
    # 注意 ra 的取值是"保留哪一个"：ra="sa_only" 表示残差注意力只留 sa（即删掉 ca）
    "noCAfull": dict(asn=True, ra="sa_only", ca=False, revin=False,
                     asn_ca=False, asn_sa=True),
    "noSAfull": dict(asn=True, ra="ca_only", ca=True,  revin=False,
                     asn_ca=True, asn_sa=False),
    # 只删编码器 9 + sn 5 + block 内 ASN 20 的通道注意力（-34），保留 block 残差 ca 与 ECA
    "noCEonly": dict(asn=True, ra=True, ca=True, revin=False,
                     asn_ca=False, asn_sa=True, asn_ca_enc=False),
}


def build(name):
    if name not in REGISTRY:
        raise ValueError(f"未知变体 {name}，可选：{list(REGISTRY)}")
    return MRASNNV(**REGISTRY[name])


if __name__ == "__main__":
    for n in REGISTRY:
        m = build(n)
        print(f"{n:7s} {sum(p.numel() for p in m.parameters()):,}")
