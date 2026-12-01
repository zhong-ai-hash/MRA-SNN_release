#!/usr/bin/env python3
"""Generate JIM single-column figures from the frozen v2 evidence.

The figures are drawn at approximately the final printed width (5.15 in) so
that typography is not reduced by LaTeX scaling.  The script reads only
v2/results/paper_tables.json and v2/results/analysis/confusion_matrix.npz;
it does not create or alter any experimental result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch


BLUE = "#2A5783"
OCHRE = "#B07A45"
GRAY = "#707070"
INK = "#202020"
LIGHT_GRAY = "#D8D8D8"
PALE_BLUE = "#EAF0F5"
PALE_OCHRE = "#F5EFE7"
PALE_GRAY = "#F2F3F4"

WIDTH = 5.15
ATTENTION_CONDITIONS = ("clean", "snr30", "snr25", "snr20")
ATTENTION_ORDER = (
    "g3_noASN",
    "g3c_noCEonly",
    "g3b_noCAfull",
    "g3_noCA",
    "g3_noRA",
    "g3b_noSAfull",
)
ATTENTION_LABELS = {
    "g3_noASN": "ASN \u2192 LIF (90)",
    "g3c_noCEonly": "ASN-site channel (34)",
    "g3b_noCAfull": "All channel (51)",
    "g3_noCA": "ECA only (7)",
    "g3_noRA": "Residual attention (24)",
    "g3b_noSAfull": "All spatial (70)",
}
CONDITION_LABELS = {
    "clean": "Clean",
    "snr30": "30 dB",
    "snr25": "25 dB",
    "snr20": "20 dB",
    "snr10": "10 dB",
    "snr0": "0 dB",
}
NOISE_GROUPS = ("train0", "train10")
NOISE_CONDITIONS = ("clean", "snr10", "snr0")
GROUP_LABELS = {
    "clean": "Clean-trained",
    "train0": "Trained at 0 dB",
    "train10": "Trained at 10 dB",
}
CONTRAST_STYLE = {
    "revin-base": dict(marker="o", color=BLUE, label="Full normalization \u2212 base"),
    "revin-revinsub": dict(marker="s", color=OCHRE, label="Variance term"),
    "revinsub-base": dict(
        marker="^",
        color=GRAY,
        markerfacecolor="white",
        label="Mean term",
    ),
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "axes.labelsize": 7.4,
            "axes.titlesize": 7.9,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(
        out_dir / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    plt.close(fig)


def p_mark(p_holm: float) -> str:
    if p_holm < 0.001:
        return "***"
    if p_holm < 0.01:
        return "**"
    if p_holm < 0.05:
        return "*"
    return ""


def find_tag(records: list[dict], tag: str) -> dict:
    matches = [record for record in records if record["tag"] == tag]
    if len(matches) != 1:
        raise ValueError(f"expected one record for {tag}, found {len(matches)}")
    return matches[0]


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    face: str = "white",
    edge: str = INK,
    fontsize: float = 7.0,
    dashed: bool = False,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=face,
            edgecolor=edge,
            linewidth=0.75,
            linestyle="--" if dashed else "-",
            zorder=3,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        linespacing=1.12,
        zorder=4,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.7,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def make_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, 5.45))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    ax.axis("off")

    left_x, left_w = 0.15, 4.55
    right_x, right_w = 5.35, 4.50

    box(ax, left_x, 88.5, left_w, 7.2, "Vibration segment\n1 \u00d7 1024, replicated over T = 4", face=PALE_GRAY)
    box(ax, left_x, 78.2, left_w, 7.2, "RevIN (optional)\nmean and variance rescaling", dashed=True)
    arrow(ax, (2.42, 88.5), (2.42, 85.4))

    ax.add_patch(
        FancyBboxPatch(
            (left_x - 0.02, 47.0),
            left_w + 0.04,
            28.8,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="#FAFAFA",
            edgecolor=GRAY,
            linewidth=0.6,
            linestyle="--",
            zorder=1,
        )
    )
    ax.text(
        left_x + 0.10,
        74.2,
        "Three parallel temporal encoders",
        ha="left",
        va="center",
        fontsize=7.0,
        color=GRAY,
    )
    lane_y = (64.2, 56.6, 49.0)
    for y, kernel in zip(lane_y, (3, 5, 7)):
        box(
            ax,
            left_x + 0.10,
            y,
            left_w - 0.20,
            6.4,
            f"k={kernel}: Conv 1\u219232, BN, ASN(32), pool\nConv 32\u219264, BN",
            face=PALE_BLUE,
            fontsize=6.2,
        )
    arrow(ax, (2.42, 78.2), (2.42, 75.8))

    box(ax, left_x, 37.2, left_w, 7.0, "Concatenate\n192 channels", face=PALE_GRAY)
    arrow(ax, (2.42, 47.0), (2.42, 44.2))
    box(ax, left_x, 27.0, left_w, 7.0, "ECA\n7 channel gates", face=PALE_BLUE)
    arrow(ax, (2.42, 37.2), (2.42, 34.0))

    box(ax, right_x, 82.0, right_w, 8.6, "SN\nASN(192), 5 C + 7 S", face=PALE_BLUE)
    arrow(ax, (4.70, 30.5), (5.35, 86.3))
    box(
        ax,
        right_x,
        68.5,
        right_w,
        10.2,
        "AttResBlock 192 \u2192 256, stride 2\nASN + channel/spatial attention",
        face=PALE_BLUE,
        fontsize=7.0,
    )
    arrow(ax, (7.60, 82.0), (7.60, 78.7))
    box(
        ax,
        right_x,
        55.0,
        right_w,
        10.2,
        "AttResBlock 256 \u2192 512, stride 2\nASN + channel/spatial attention",
        face=PALE_BLUE,
        fontsize=7.0,
    )
    arrow(ax, (7.60, 68.5), (7.60, 65.2))
    box(ax, right_x, 43.5, right_w, 8.6, "Global average pool\nmean over T = 4", face=PALE_GRAY)
    arrow(ax, (7.60, 55.0), (7.60, 52.1))
    box(ax, right_x, 32.0, right_w, 8.6, "Fully connected 512 \u2192 15\nclass logits", face=PALE_GRAY)
    arrow(ax, (7.60, 43.5), (7.60, 40.6))
    box(ax, right_x, 21.0, right_w, 7.0, "15-class bearing condition", face="white")
    arrow(ax, (7.60, 32.0), (7.60, 28.0))

    ax.add_patch(
        FancyBboxPatch(
            (0.15, 2.2),
            9.70,
            14.3,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="white",
            edgecolor=GRAY,
            linewidth=0.6,
            linestyle=":",
            zorder=1,
        )
    )
    ax.text(
        0.32,
        13.5,
        "Probe sites and attention budget",
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.32,
        9.1,
        "C: channel gate; S: spatial gate. Encoder ASN, SN, block ASN,\n"
        "block attention, and ECA contain 51 C + 70 S = 121 weights.",
        ha="left",
        va="top",
        fontsize=6.4,
        color=GRAY,
        linespacing=1.25,
    )

    save(fig, out_dir, "fig_architecture")


def make_weight_partition(out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 5.45))

    site_rows = [
        ("Encoder ASN", 9, 21),
        ("SN ASN", 5, 7),
        ("Block ASN", 20, 28),
        ("Block attention", 10, 14),
        ("ECA", 7, 0),
    ]
    y1 = np.arange(len(site_rows))[::-1]
    for y, (_, channels, spatial) in zip(y1, site_rows):
        axes[0].barh(y, channels, height=0.58, color=BLUE, edgecolor="white", linewidth=0.6)
        axes[0].barh(
            y,
            spatial,
            left=channels,
            height=0.58,
            color=OCHRE,
            edgecolor="white",
            linewidth=0.6,
        )
        axes[0].text(
            channels + spatial + 1.1,
            y,
            f"{channels + spatial}",
            va="center",
            ha="left",
            fontsize=7.2,
        )
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels([row[0] for row in site_rows])
    axes[0].set_xlim(0, 55)
    axes[0].set_xlabel("Attention weights")
    axes[0].set_title("(a) Partition by site", loc="left", pad=5)
    axes[0].grid(axis="x", color=LIGHT_GRAY, linewidth=0.45, alpha=0.8)
    axes[0].set_axisbelow(True)
    axes[0].legend(
        handles=[
            Patch(facecolor=BLUE, edgecolor="white", label="channel"),
            Patch(facecolor=OCHRE, edgecolor="white", label="spatial"),
        ],
        loc="lower right",
        frameon=False,
        ncol=2,
        handlelength=1.2,
        columnspacing=0.8,
    )

    probe_rows = [
        ("noCEonly: ASN-site C", 34, 0),
        ("noCAfull: all C", 51, 0),
        ("noSAfull: all S", 0, 70),
        ("noASN: ASN C + S", 34, 56),
        ("noRA: block attention", 10, 14),
        ("noCA: ECA", 7, 0),
    ]
    y2 = np.arange(len(probe_rows))[::-1]
    for y, (_, channels, spatial) in zip(y2, probe_rows):
        axes[1].barh(y, channels, height=0.58, color=BLUE, edgecolor="white", linewidth=0.6)
        axes[1].barh(
            y,
            spatial,
            left=channels,
            height=0.58,
            color=OCHRE,
            edgecolor="white",
            linewidth=0.6,
        )
        axes[1].text(
            channels + spatial + 1.5,
            y,
            f"{channels + spatial}",
            va="center",
            ha="left",
            fontsize=7.2,
        )
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels([row[0] for row in probe_rows])
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Weights removed by probe")
    axes[1].set_title("(b) Probe coverage", loc="left", pad=5)
    axes[1].grid(axis="x", color=LIGHT_GRAY, linewidth=0.45, alpha=0.8)
    axes[1].set_axisbelow(True)

    fig.text(
        0.01,
        0.012,
        "34 C + 56 S = 90 (ASN)  |  + 10 C + 14 S = 24 (block)  |  "
        "+ 7 C (ECA)  =  121 weights.",
        ha="left",
        va="bottom",
        fontsize=6.7,
        color=INK,
    )
    fig.subplots_adjust(
        left=0.215,
        right=0.985,
        bottom=0.135,
        top=0.965,
        hspace=0.55,
    )
    save(fig, out_dir, "fig_weight_partition")


def class_names(tags: np.ndarray) -> list[str]:
    names = [
        "H",
        "O25",
        "O50",
        "O100",
        "O150",
        "O200",
        "O250",
        "O300",
        "I0",
        "I50",
        "I100",
        "I150",
        "I200",
        "I250",
        "I300",
    ]
    if len(tags) != 15:
        raise ValueError("expected 15 model tags in the confusion tensor")
    return names


def make_confusion(out_dir: Path, npz_path: Path) -> None:
    payload = np.load(npz_path)
    names = class_names(payload["tags"])
    panels = (("clean", "(a) Clean test"), ("snr20", "(b) 20 dB test"))

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 7.15))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#EAEAEA")
    norm = PowerNorm(gamma=0.55, vmin=0.0, vmax=30.0)
    image = None

    for ax, (condition, title) in zip(axes, panels):
        counts = payload[f"b2__{condition}__counts"].astype(float)
        rows = counts.sum(axis=1, keepdims=True)
        if rows.shape[0] != 15 or np.any(rows == 0):
            raise ValueError(f"bad confusion matrix at {condition}")
        rates = 100.0 * counts / rows
        errors = rates.copy()
        np.fill_diagonal(errors, np.nan)
        image = ax.imshow(
            errors,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_xticks(np.arange(15))
        ax.set_yticks(np.arange(15))
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=6.2)
        ax.set_yticklabels(names, fontsize=6.2)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title, loc="left", pad=4, fontsize=7.9)
        ax.tick_params(length=2, pad=1.3)

        for row in range(15):
            for col in range(15):
                value = rates[row, col]
                if row == col:
                    ax.text(
                        col,
                        row,
                        f"{value:.0f}",
                        ha="center",
                        va="center",
                        fontsize=5.6,
                        color=INK,
                    )
                elif value >= 2.0:
                    ax.text(
                        col,
                        row,
                        f"{value:.0f}",
                        ha="center",
                        va="center",
                        fontsize=5.3,
                        color="white" if value > 10.0 else INK,
                    )

    colorbar = fig.colorbar(
        image,
        ax=axes,
        orientation="vertical",
        fraction=0.025,
        pad=0.045,
    )
    colorbar.set_label("Off-diagonal rate (% of true class)", fontsize=6.9)
    colorbar.ax.tick_params(labelsize=6.3, width=0.6, length=2)
    fig.text(
        0.01,
        0.006,
        "Diagonal cells: recall (%).  Off-diagonal cells: row-normalised; "
        "values below 2% unlabelled; colour saturates at 30%.",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=GRAY,
    )
    fig.subplots_adjust(
        left=0.12,
        right=0.86,
        bottom=0.13,
        top=0.965,
        hspace=0.42,
    )
    save(fig, out_dir, "fig_confusion")


def make_attention_forest(tables: dict, out_dir: Path) -> None:
    panels = (
        ("clean", "(a) Clean"),
        ("snr30", "(b) 30 dB"),
        ("snr25", "(c) 25 dB"),
        ("snr20", "(d) 20 dB"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2), sharey=True)
    axes = axes.ravel()
    y_positions = np.arange(len(ATTENTION_ORDER))[::-1]

    for ax, (condition, title) in zip(axes, panels):
        records = tables["attention"][condition]
        deltas, lows, highs, p_holms = [], [], [], []
        for tag in ATTENTION_ORDER:
            record = find_tag(records, tag)
            deltas.append(100.0 * record["mean_delta"])
            lows.append(100.0 * record["ci_low"])
            highs.append(100.0 * record["ci_high"])
            p_holms.append(record["p_holm"])

        for y, delta, low, high, p_holm, tag in zip(
            y_positions, deltas, lows, highs, p_holms, ATTENTION_ORDER
        ):
            color = OCHRE if tag == "g3b_noSAfull" else BLUE
            ax.errorbar(
                delta,
                y,
                xerr=[[delta - low], [high - delta]],
                fmt="o",
                ms=3.9,
                color=color,
                ecolor=color,
                elinewidth=0.9,
                capsize=2.0,
                capthick=0.8,
                zorder=3,
            )
            mark = p_mark(p_holm)
            if mark:
                ax.text(
                    min(high + 0.12, 1.85),
                    y + 0.12,
                    mark,
                    ha="left",
                    va="center",
                    fontsize=6.5,
                    color=color,
                    fontweight="bold",
                )

        ax.axvline(0.0, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_title(title, loc="left", pad=4)
        ax.set_xlim(-7.0, 2.0)
        ax.set_yticks(y_positions)
        ax.set_xlabel("Paired accuracy difference (pt)")
        ax.grid(axis="x", color=LIGHT_GRAY, lw=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=3)

    axes[0].set_yticklabels([ATTENTION_LABELS[tag] for tag in ATTENTION_ORDER])
    axes[2].set_yticklabels([ATTENTION_LABELS[tag] for tag in ATTENTION_ORDER])

    legend_items = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.9, ms=3.9, label="Neuron / channel"),
        Line2D([0], [0], marker="o", color=OCHRE, lw=0.9, ms=3.9, label="Spatial"),
    ]
    fig.legend(
        handles=legend_items,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.57, 1.012),
    )
    fig.text(
        0.01,
        0.006,
        "95% CI from paired t tests (n = 8); Holm correction within six probes "
        "per condition. * p < .05, ** p < .01, *** p < .001.",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=GRAY,
    )
    fig.subplots_adjust(
        left=0.29,
        right=0.985,
        bottom=0.09,
        top=0.935,
        wspace=0.12,
        hspace=0.36,
    )
    save(fig, out_dir, "fig_attention_forest")


def make_channel_seed(tables: dict, out_dir: Path) -> None:
    seed_data = tables["channel_probe_seeds"]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 5.1), sharex=True)
    x = np.arange(len(ATTENTION_CONDITIONS))

    for ax, field, letter, ylabel in (
        (
            axes[0],
            "loss_all_channel",
            "(a)",
            "Loss from all 51 channel gates (pt)",
        ),
        (
            axes[1],
            "extra_loss_from_remaining_gates",
            "(b)",
            "Extra loss over the 34-gate probe (pt)",
        ),
    ):
        values_by_seed: dict[int, list[float]] = {}
        for x_pos, condition in enumerate(ATTENTION_CONDITIONS):
            records = sorted(
                seed_data[condition],
                key=lambda record: record["seed"],
            )
            if len(records) != 8:
                raise ValueError(f"expected eight seeds at {condition}")
            for record in records:
                values_by_seed.setdefault(record["seed"], []).append(
                    100.0 * record[field]
                )

        for values in values_by_seed.values():
            ax.plot(x, values, color=LIGHT_GRAY, lw=0.7, zorder=1)
            ax.plot(x, values, "o", ms=3.4, color=BLUE, alpha=0.72, zorder=2)

        means = [
            np.mean([100.0 * r[field] for r in seed_data[c]])
            for c in ATTENTION_CONDITIONS
        ]
        ax.plot(x, means, color=OCHRE, lw=1.25, zorder=4)
        ax.plot(
            x,
            means,
            "D",
            ms=4.3,
            color=OCHRE,
            markerfacecolor="white",
            markeredgewidth=1.0,
            zorder=5,
        )
        ax.axhline(0.0, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in ATTENTION_CONDITIONS])
        ax.set_ylabel(ylabel)
        panel_title = "All 51 channel gates" if letter == "(a)" else "Remaining 17 gates"
        ax.set_title(f"{letter} {panel_title}", loc="left", pad=4)
        ax.grid(axis="y", color=LIGHT_GRAY, lw=0.45, alpha=0.8)
        ax.set_axisbelow(True)

    handles = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.0, ms=3.4, label="Seed"),
        Line2D(
            [0],
            [0],
            marker="D",
            color=OCHRE,
            markerfacecolor="white",
            lw=1.25,
            ms=4.3,
            label="Mean",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.57, 1.012),
    )
    fig.subplots_adjust(
        left=0.14,
        right=0.985,
        bottom=0.07,
        top=0.935,
        hspace=0.35,
    )
    save(fig, out_dir, "fig_channel_seed")


def contrast_panel(
    ax: plt.Axes,
    contrasts: dict,
    group: str,
    letter: str,
    xlim: tuple[float, float],
) -> None:
    conditions = (
        NOISE_CONDITIONS if group in NOISE_GROUPS else ATTENTION_CONDITIONS
    )
    y_base = np.arange(len(conditions))[::-1].astype(float)
    offsets = {
        "revin-base": 0.20,
        "revin-revinsub": 0.0,
        "revinsub-base": -0.20,
    }
    for contrast_name, spec in CONTRAST_STYLE.items():
        for y, condition in zip(y_base, conditions):
            matches = [
                record
                for record in contrasts[condition]
                if record["contrast"] == contrast_name
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected one {contrast_name} record at {condition}"
                )
            record = matches[0]
            value = 100.0 * record["mean_delta"]
            low = 100.0 * record["ci_low"]
            high = 100.0 * record["ci_high"]
            axis_y = y + offsets[contrast_name]
            ax.errorbar(
                value,
                axis_y,
                xerr=[[value - low], [high - value]],
                fmt=spec["marker"],
                ms=3.7,
                color=spec["color"],
                markerfacecolor=spec.get("markerfacecolor", spec["color"]),
                markeredgewidth=0.8,
                ecolor=spec["color"],
                elinewidth=0.85,
                capsize=1.8,
                capthick=0.7,
                zorder=3,
            )
            mark = p_mark(record["p_holm"])
            if mark:
                ax.text(
                    min(high + 0.015 * (xlim[1] - xlim[0]), xlim[1] - 1.5),
                    axis_y + 0.045,
                    mark,
                    ha="left",
                    va="center",
                    fontsize=6.2,
                    color=spec["color"],
                    fontweight="bold",
                )

    ax.axvline(0.0, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y_base)
    ax.set_yticklabels([CONDITION_LABELS[c] for c in conditions])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.55, len(conditions) - 0.45)
    ax.set_title(f"({letter}) {GROUP_LABELS[group]}", loc="left", pad=4)
    ax.set_xlabel("Paired accuracy difference (pt)")
    ax.grid(axis="x", color=LIGHT_GRAY, lw=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=3)


def make_normalization_effects(tables: dict, out_dir: Path) -> None:
    contrasts = tables["normalization"]["contrasts"]
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 5.45))
    contrast_panel(axes[0], contrasts["clean"], "clean", "a", (-5.2, 4.2))
    contrast_panel(axes[1], contrasts["train0"], "train0", "b", (-10.0, 43.0))
    contrast_panel(axes[2], contrasts["train10"], "train10", "c", (-10.0, 44.0))

    handles = [
        Line2D(
            [0],
            [0],
            marker=spec["marker"],
            color=spec["color"],
            markerfacecolor=spec.get("markerfacecolor", spec["color"]),
            lw=0.85,
            ms=3.7,
            label=spec["label"],
        )
        for spec in CONTRAST_STYLE.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.56, 1.012),
    )
    fig.text(
        0.01,
        0.006,
        "95% CI; Holm correction across the three contrasts at each "
        "condition. * p < .05, ** p < .01, *** p < .001.",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=GRAY,
    )
    fig.subplots_adjust(
        left=0.13,
        right=0.985,
        bottom=0.10,
        top=0.935,
        hspace=0.60,
    )
    save(fig, out_dir, "fig_normalization_effects")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        type=Path,
        default=Path("v2/results/paper_tables.json"),
    )
    parser.add_argument(
        "--confusion",
        type=Path,
        default=Path("v2/results/analysis/confusion_matrix.npz"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("v3/figures"),
    )
    args = parser.parse_args()

    style()
    tables = load_json(args.tables)
    if tables.get("coverage", {}).get("present") != 102:
        raise ValueError("formal coverage is not 102")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_architecture(args.out_dir)
    make_weight_partition(args.out_dir)
    make_confusion(args.out_dir, args.confusion)
    make_attention_forest(tables, args.out_dir)
    make_channel_seed(tables, args.out_dir)
    make_normalization_effects(tables, args.out_dir)
    print(f"wrote JIM figures to {args.out_dir}")


if __name__ == "__main__":
    main()
