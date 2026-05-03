"""
step5_generate_report.py — Generate charts & final report tables
Computer Vision (534) | Sinchana S Arun (ssa223)

Run after step4:
    python step5_generate_report.py

What it produces (all saved to results/charts/):
    h1_accuracy_vs_ambiguity.png   — grouped bar chart for H1
    h2_illusion_vs_standard.png    — side-by-side bar chart for H2
    h2_hallucination_rate.png      — hallucination rate comparison for H2
    h3_overall_accuracy.png        — overall accuracy ranking for H3
    full_summary_table.png         — table rendered as an image for the report
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

from config import SCORES_CSV, CHARTS_DIR, RESULTS_DIR

matplotlib.rcParams.update({
    "font.family":  "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
    "figure.dpi":        150,
})

PALETTE = {
    "chatgpt": "#10A37F",   # green  (OpenAI brand)
    "gemini":  "#4285F4",   # blue   (Google brand)
}
AMBIG_ORDER  = ["low", "medium", "high"]
ITYPE_ORDER  = ["standard", "illusion"]


# ──────────────────────────────────────────────────────────────
#  Load data
# ──────────────────────────────────────────────────────────────

def load_df() -> pd.DataFrame:
    if not Path(SCORES_CSV).exists():
        raise FileNotFoundError(
            f"{SCORES_CSV} not found. Run step4_score_analyze.py first."
        )
    df = pd.read_csv(SCORES_CSV)
    df["correct"]     = df["correct"].astype(bool)
    df["hallucinated"] = df["hallucinated"].astype(bool)
    return df


# ──────────────────────────────────────────────────────────────
#  Shared helpers
# ──────────────────────────────────────────────────────────────

def bar_group(ax, pivot: pd.DataFrame, title: str, ylabel: str,
              palette: dict, ylim=(0, 105)):
    """Draw a grouped bar chart from a pivot (index=category, columns=models)."""
    models   = list(pivot.columns)
    cats     = list(pivot.index)
    n_models = len(models)
    x        = np.arange(len(cats))
    width    = 0.65 / n_models

    for i, model in enumerate(models):
        offset = (i - n_models / 2 + 0.5) * width
        color  = palette.get(model, f"C{i}")
        bars   = ax.bar(x + offset, pivot[model], width, label=model,
                        color=color, alpha=0.88, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1,
                        f"{h:.1f}%", ha="center", va="bottom",
                        fontsize=7.5, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.legend(title="Model", fontsize=9, title_fontsize=9)


def save(fig, name: str):
    path = Path(CHARTS_DIR) / name
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
#  Chart 1 — H1: Accuracy vs ambiguity level
# ──────────────────────────────────────────────────────────────

def chart_h1(df: pd.DataFrame):
    agg = (
        df.groupby(["ambiguity_level", "model"])["correct"]
        .mean().mul(100).round(1).reset_index()
    )
    agg.columns = ["ambiguity_level", "model", "accuracy"]
    pivot = (
        agg.pivot(index="ambiguity_level", columns="model", values="accuracy")
        .reindex(AMBIG_ORDER)
    )
    # Filter to only models present
    palette = {m: PALETTE.get(m, f"C{i}") for i, m in enumerate(pivot.columns)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "H1 — Model Accuracy Decreases as Visual Ambiguity Increases",
        fontsize=13, fontweight="bold", y=1.01
    )

    # Left: grouped bar
    bar_group(axes[0], pivot,
              title="Accuracy by Ambiguity Level",
              ylabel="Accuracy (%)",
              palette=palette)
    axes[0].set_xlabel("Ambiguity Level", fontsize=10)

    # Right: line chart to emphasise trend
    for model in pivot.columns:
        axes[1].plot(AMBIG_ORDER, pivot[model], marker="o",
                     color=palette.get(model), linewidth=2.2,
                     label=model, markersize=7)
        for j, level in enumerate(AMBIG_ORDER):
            y = pivot.loc[level, model]
            if not np.isnan(y):
                axes[1].annotate(f"{y:.1f}%", (level, y),
                                 textcoords="offset points", xytext=(5, 4),
                                 fontsize=8, color=palette.get(model))
    axes[1].set_xlabel("Ambiguity Level", fontsize=10)
    axes[1].set_ylabel("Accuracy (%)", fontsize=10)
    axes[1].set_title("Accuracy Trend Across Ambiguity Levels", fontsize=12,
                       fontweight="bold", pad=8)
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    axes[1].set_ylim(0, 105)
    axes[1].legend(title="Model", fontsize=9)

    fig.tight_layout()
    save(fig, "h1_accuracy_vs_ambiguity.png")


# ──────────────────────────────────────────────────────────────
#  Chart 2 — H2: Illusion vs standard accuracy
# ──────────────────────────────────────────────────────────────

def chart_h2(df: pd.DataFrame):
    agg = (
        df.groupby(["image_type", "model"])
        .agg(accuracy=("correct", "mean"), hall=("hallucinated", "mean"))
        .mul(100).round(1).reset_index()
    )
    pivot_acc  = agg.pivot(index="image_type", columns="model", values="accuracy").reindex(ITYPE_ORDER)
    pivot_hall = agg.pivot(index="image_type", columns="model", values="hall").reindex(ITYPE_ORDER)
    palette    = {m: PALETTE.get(m, f"C{i}") for i, m in enumerate(pivot_acc.columns)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "H2 — VLMs Perform Worse on Illusion Images than Standard Images",
        fontsize=13, fontweight="bold", y=1.01
    )

    bar_group(axes[0], pivot_acc,
              title="Accuracy: Illusion vs Standard",
              ylabel="Accuracy (%)", palette=palette)
    axes[0].set_xlabel("Image Type", fontsize=10)

    bar_group(axes[1], pivot_hall,
              title="Hallucination Rate: Illusion vs Standard",
              ylabel="Hallucination Rate (%)", palette=palette)
    axes[1].set_xlabel("Image Type", fontsize=10)

    fig.tight_layout()
    save(fig, "h2_illusion_vs_standard.png")


# ──────────────────────────────────────────────────────────────
#  Chart 3 — H3: Overall accuracy ranking
# ──────────────────────────────────────────────────────────────

def chart_h3(df: pd.DataFrame):
    agg = (
        df.groupby("model")["correct"]
        .mean().mul(100).round(1)
        .sort_values(ascending=False)
        .reset_index()
    )
    agg.columns = ["model", "accuracy"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [PALETTE.get(m, f"C{i}") for i, m in enumerate(agg["model"])]
    bars   = ax.barh(agg["model"][::-1], agg["accuracy"][::-1],
                     color=colors[::-1], alpha=0.88, edgecolor="white")
    for bar, val in zip(bars, agg["accuracy"][::-1]):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)

    ax.set_xlabel("Overall Accuracy (%)", fontsize=10)
    ax.set_title(
        "H3 — Overall Accuracy per Model\n"
        "(Higher accuracy = closer alignment with human-annotated ground truth)",
        fontsize=11, fontweight="bold"
    )
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlim(0, 115)
    fig.tight_layout()
    save(fig, "h3_overall_accuracy.png")


# ──────────────────────────────────────────────────────────────
#  Chart 4 — Full summary table rendered as image
# ──────────────────────────────────────────────────────────────

def chart_summary_table(df: pd.DataFrame):
    AMBIG_ORDER_local = ["low", "medium", "high"]

    rows = []
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        row = {"Model": model}
        row["Overall Acc (%)"]  = f"{sub['correct'].mean() * 100:.1f}"
        row["Overall Hall (%)"] = f"{sub['hallucinated'].mean() * 100:.1f}"
        for itype in ["illusion", "standard"]:
            s = sub[sub["image_type"] == itype]
            row[f"{itype.title()} Acc (%)"] = (
                f"{s['correct'].mean() * 100:.1f}" if len(s) else "—"
            )
        for level in AMBIG_ORDER_local:
            s = sub[sub["ambiguity_level"] == level]
            row[f"{level.title()} Ambig (%)"] = (
                f"{s['correct'].mean() * 100:.1f}" if len(s) else "—"
            )
        rows.append(row)

    table_df = pd.DataFrame(rows)
    col_labels = list(table_df.columns)
    cell_text  = table_df.values.tolist()

    fig, ax = plt.subplots(figsize=(14, 1.2 + 0.55 * len(rows)))
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)

    # Style header row
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#4C72B0")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Alternate row shading
    for i in range(1, len(rows) + 1):
        bg = "#F2F4F8" if i % 2 == 0 else "white"
        for j in range(len(col_labels)):
            tbl[i, j].set_facecolor(bg)

    ax.set_title(
        "Comprehensive Results Summary",
        fontsize=13, fontweight="bold", pad=12
    )
    fig.tight_layout()
    save(fig, "full_summary_table.png")


# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    Path(CHARTS_DIR).mkdir(parents=True, exist_ok=True)

    df = load_df()
    print(f"Loaded {len(df)} rows from {SCORES_CSV}\n")
    print("Generating charts ...")

    chart_h1(df)
    chart_h2(df)
    chart_h3(df)
    chart_summary_table(df)

    print(f"\n✓ All charts saved to {CHARTS_DIR}/")
    print("  You can now include these images directly in your Phase 3 report.")
