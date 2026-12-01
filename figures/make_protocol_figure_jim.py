"""Generate the JIM measurement-chain figure at single-column width.

The PDF is designed at 5.15 in wide so that it can be included with
``\\includegraphics[width=\\textwidth]`` without shrinking the typography.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


BLUE = "#2A5783"
GRAY = "#7A7A7A"
OCHRE = "#B07A45"
PALE_BLUE = "#EAF0F5"
PALE_OCHRE = "#F5EFE7"
PALE_GRAY = "#F2F3F4"


def add_step(ax, y, number, title, line_one, line_two, edge, face):
    x = 0.04
    width = 0.92
    height = 0.135
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.0,
            edgecolor=edge,
            facecolor=face,
            mutation_aspect=1.0,
        )
    )
    ax.text(
        x + 0.022,
        y + height - 0.020,
        number,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=edge,
    )
    ax.text(
        x + 0.062,
        y + height - 0.020,
        title,
        ha="left",
        va="top",
        fontsize=8.7,
        fontweight="bold",
        color="#202020",
    )
    ax.text(
        x + 0.062,
        y + height - 0.062,
        line_one + "\n" + line_two,
        ha="left",
        va="top",
        fontsize=7.6,
        linespacing=1.28,
        color="#333333",
    )


def add_panel(ax, x, y, width, height, title, body, edge, face):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=0.8,
            edgecolor=edge,
            facecolor=face,
            mutation_aspect=1.0,
        )
    )
    ax.text(
        x + 0.018,
        y + height - 0.018,
        title,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#333333",
    )
    ax.text(
        x + 0.018,
        y + height - 0.060,
        body,
        ha="left",
        va="top",
        fontsize=7.4,
        linespacing=1.32,
        color="#333333",
    )


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(5.15, 6.05))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.04,
        0.972,
        "Measurement chain",
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        0.96,
        0.972,
        "Evidence fixed before testing",
        ha="right",
        va="top",
        fontsize=7.5,
        color=GRAY,
    )

    steps = [
        (
            "1",
            "Class-stratified split",
            "1,155 / 315 / 630 segments (55/15/30)",
            "77 / 21 / 42 per class; one split per seed",
            BLUE,
            PALE_BLUE,
        ),
        (
            "2",
            "Train, then select on validation",
            "100 epochs; batch 64; Adam 10$^{-2}$; T = 4; threshold = 1.0",
            "Checkpoint chosen by validation; test set untouched",
            BLUE,
            PALE_BLUE,
        ),
        (
            "3",
            "Evaluate the test set once",
            "Clean, 30, 25, 20 dB; five noise realisations per seed",
            "No test-driven tuning or checkpoint reselection",
            OCHRE,
            PALE_OCHRE,
        ),
        (
            "4",
            "Pair and bound the effect",
            "\u0394 = B \u2212 A for the same seed and split; 95% CI",
            "Holm within the stated family; MDE80 and per-seed signs",
            OCHRE,
            PALE_OCHRE,
        ),
    ]

    ys = [0.785, 0.610, 0.435, 0.260]
    for step, y in zip(steps, ys):
        add_step(ax, y, *step)

    for y_upper, y_lower in zip(ys[:-1], ys[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (0.50, y_upper - 0.006),
                (0.50, y_lower + 0.139),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=1.0,
                color=GRAY,
            )
        )

    add_panel(
        ax,
        0.04,
        0.035,
        0.445,
        0.175,
        "Reported evidence",
        "102 formal runs\n"
        "72 clean: 9 \u00d7 8 seeds\n"
        "30 noise-trained: 6 \u00d7 5 seeds\n"
        "26 pilot runs excluded",
        GRAY,
        PALE_GRAY,
    )
    add_panel(
        ax,
        0.515,
        0.035,
        0.445,
        0.175,
        "Decision record",
        "Probe support; deletion site\n"
        "Pairing unit; correction family\n"
        "Resolution; per-seed structure",
        OCHRE,
        PALE_OCHRE,
    )

    out_pdf = Path(__file__).with_name("fig_protocol.pdf")
    out_png = Path(__file__).with_name("fig_protocol.png")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


if __name__ == "__main__":
    main()
