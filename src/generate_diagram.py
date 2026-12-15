"""
Phase 10 (Step 10.1): Generate a clean system architecture diagram
(`report/architecture_diagram.png`) showing:
Webpage -> Logo Candidates -> Visual Features -> Textual Features -> ML Model -> Decision
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def draw_box(ax, x, y, w, h, title, subtitle, facecolor="#edf2f7", edgecolor="#2b6cb0"):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.0,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#1a202c",
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#4a5568",
    )


def draw_arrow(ax, x1, y1, x2, y2, rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            lw=2.0,
            color="#2d3748",
            connectionstyle=conn,
        ),
    )


def main():
    os.makedirs("report", exist_ok=True)
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "Hybrid ML-Based Phishing Website Detection Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#1a202c",
    )
    ax.text(
        0.5,
        0.86,
        "Adapted from Tan et al. (2023) — Joint Visual & Textual Identity with Supervised ML Classification",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#4a5568",
    )

    draw_box(ax, 0.025, 0.45, 0.145, 0.23, "1. Webpage", "Local HTML + URL\n(Chrome Headless)", "#ebf8ff", "#3182ce")
    draw_box(ax, 0.215, 0.45, 0.155, 0.23, "2. Logo Candidates", "<img>/<svg> in Viewport\n& Section 3.1.2 Filter", "#ebf8ff", "#3182ce")

    # Parallel feature branches
    draw_box(ax, 0.425, 0.57, 0.185, 0.21, "3A. Visual Features", "F1-F8 (Position, Padding,\nColour, Ratio, Size)", "#fefcbf", "#b7791f")
    draw_box(ax, 0.425, 0.21, 0.185, 0.21, "3B. Textual Identity", "Weighted Keywords,\nTesseract OCR & Domain", "#e6fffa", "#2c7a7b")

    # Fusion -> ML -> Decision
    draw_box(ax, 0.665, 0.45, 0.150, 0.23, "4. ML Classifier", "Random Forest / XGBoost\n(Feature Vector Fusion)", "#faf5ff", "#6b46c1")
    draw_box(ax, 0.860, 0.45, 0.115, 0.23, "5. Decision", "Phishing (1)\nor\nLegitimate (0)", "#fff5f5", "#c53030")

    # Arrows cleanly spaced between boxes
    draw_arrow(ax, 0.182, 0.565, 0.203, 0.565)
    draw_arrow(ax, 0.382, 0.60, 0.413, 0.66)
    draw_arrow(ax, 0.382, 0.50, 0.413, 0.34)
    # Curved arrow from bottom of Webpage to left of Textual Identity
    draw_arrow(ax, 0.098, 0.435, 0.413, 0.28, rad=0.22)
    draw_arrow(ax, 0.622, 0.66, 0.653, 0.60)
    draw_arrow(ax, 0.622, 0.32, 0.653, 0.52)
    draw_arrow(ax, 0.827, 0.565, 0.848, 0.565)

    ax.text(
        0.5,
        0.06,
        "Note: Replaces Tan et al. (2023) live search-engine query verification with offline-capable ML classification on joint visual-textual features.",
        ha="center",
        va="center",
        fontsize=8.5,
        style="italic",
        color="#4a5568",
    )

    fig.tight_layout()
    out_path = "report/architecture_diagram.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
