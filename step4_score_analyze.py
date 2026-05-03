"""
step4_score_analyze.py — Score responses & test all 3 hypotheses
Computer Vision (534) | Sinchana S Arun (ssa223)

Run after step3:
    python step4_score_analyze.py

What it does:
    1. Loads results/model_responses.json
    2. Builds a flat DataFrame (one row per image × model)
    3. Prints results tables for each hypothesis:
          H1 — Accuracy vs. ambiguity level (low / medium / high)
          H2 — Accuracy on illusion vs. standard images
          H3 — Overall performance ranking as proxy for model-size alignment
    4. Saves results/scores.csv and results/summary.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from config import RESPONSES_FILE, SCORES_CSV, SUMMARY_CSV, RESULTS_DIR


# ──────────────────────────────────────────────────────────────
#  Load & flatten
# ──────────────────────────────────────────────────────────────

def load_flat_df(responses_file: str) -> pd.DataFrame:
    """
    Convert the nested model_responses JSON into a flat DataFrame.

    Columns:
        exp_id, model_label, image_type, ambiguity_level,
        category, subcategory, gt_answer,
        parsed_answer, correct, hallucinated
    """
    with open(responses_file, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for exp_id, entry in data.items():
        base = {
            "exp_id":          entry["exp_id"],
            "image_type":      entry["image_type"],
            "ambiguity_level": entry["ambiguity_level"],
            "category":        entry.get("category", ""),
            "subcategory":     entry.get("subcategory", ""),
            "gt_answer":       entry.get("gt_answer", ""),
        }
        for model_label, resp in entry.get("model_responses", {}).items():
            row = dict(base)
            row["model"]          = model_label
            row["parsed_answer"]  = resp.get("parsed_answer", "unclear")
            row["correct"]        = bool(resp.get("correct", False))
            row["hallucinated"]   = bool(resp.get("hallucinated", False))
            rows.append(row)

    df = pd.DataFrame(rows)
    # Coerce types
    df["correct"]     = df["correct"].astype(bool)
    df["hallucinated"] = df["hallucinated"].astype(bool)
    return df


# ──────────────────────────────────────────────────────────────
#  Helper: pretty print a DataFrame as a table
# ──────────────────────────────────────────────────────────────

def pprint(df, title="", fmt="github"):
    print()
    if title:
        print(f"  {title}")
        print("  " + "─" * len(title))
    print(tabulate(df, headers="keys", tablefmt=fmt, showindex=True,
                   floatfmt=".3f"))


# ──────────────────────────────────────────────────────────────
#  Hypothesis 1
# ──────────────────────────────────────────────────────────────

AMBIG_ORDER = ["low", "medium", "high"]

def analyze_h1(df: pd.DataFrame) -> pd.DataFrame:
    """
    H1: Model accuracy DECREASES as visual ambiguity INCREASES.

    Evidence: compute per-model accuracy at each ambiguity level;
    check whether accuracy[low] > accuracy[medium] > accuracy[high].
    """
    print("\n" + "=" * 65)
    print("  HYPOTHESIS 1: Accuracy decreases as ambiguity increases")
    print("=" * 65)

    agg = (
        df.groupby(["ambiguity_level", "model"])["correct"]
        .agg(accuracy="mean", n="count")
        .reset_index()
    )
    agg["accuracy_%"] = (agg["accuracy"] * 100).round(1)

    pivot = (
        agg.pivot(index="ambiguity_level", columns="model", values="accuracy_%")
        .reindex(AMBIG_ORDER)
    )
    pprint(pivot, title="Accuracy (%) by Ambiguity Level × Model")

    print()
    print("  Verdict per model:")
    for model in df["model"].unique():
        vals = []
        for level in AMBIG_ORDER:
            sub = agg[(agg["model"] == model) & (agg["ambiguity_level"] == level)]
            vals.append(sub["accuracy_%"].values[0] if len(sub) else float("nan"))
        valid = [v for v in vals if not np.isnan(v)]
        if len(valid) >= 2:
            mono = all(valid[i] >= valid[i + 1] for i in range(len(valid) - 1))
            direction = "↓ MONOTONICALLY DECREASING ✓" if mono else "⚠  not strictly monotonic"
        else:
            direction = "insufficient data"
        print(f"    {model:20s}: {['  ' + str(v) + '%' for v in vals]}  →  {direction}")

    return pivot


# ──────────────────────────────────────────────────────────────
#  Hypothesis 2
# ──────────────────────────────────────────────────────────────

def analyze_h2(df: pd.DataFrame) -> tuple:
    """
    H2: VLMs perform WORSE on illusion images than on standard images.

    Evidence: accuracy and hallucination rate, split by image_type.
    """
    print("\n" + "=" * 65)
    print("  HYPOTHESIS 2: Worse performance on illusion vs. standard images")
    print("=" * 65)

    agg = (
        df.groupby(["image_type", "model"])
        .agg(
            accuracy=("correct",     "mean"),
            hall_rate=("hallucinated", "mean"),
            n=("correct", "count"),
        )
        .reset_index()
    )
    agg["accuracy_%"]  = (agg["accuracy"]  * 100).round(1)
    agg["hall_rate_%"] = (agg["hall_rate"] * 100).round(1)

    pivot_acc  = agg.pivot(index="image_type", columns="model", values="accuracy_%")
    pivot_hall = agg.pivot(index="image_type", columns="model", values="hall_rate_%")
    pprint(pivot_acc,  title="Accuracy (%)  — illusion vs standard")
    pprint(pivot_hall, title="Hallucination Rate (%)  — illusion vs standard")

    print()
    print("  Verdict per model (does illusion accuracy < standard accuracy?):")
    for model in df["model"].unique():
        sub = agg[agg["model"] == model].set_index("image_type")
        std_acc = sub.loc["standard", "accuracy_%"] if "standard" in sub.index else float("nan")
        ill_acc = sub.loc["illusion", "accuracy_%"] if "illusion" in sub.index else float("nan")
        if not (np.isnan(std_acc) or np.isnan(ill_acc)):
            diff    = std_acc - ill_acc
            verdict = "SUPPORTED ✓" if diff > 0 else "NOT supported ✗"
            print(f"    {model:20s}: standard={std_acc:.1f}%, illusion={ill_acc:.1f}%,"
                  f"  Δ={diff:+.1f}%  →  H2 {verdict}")
        else:
            print(f"    {model:20s}: insufficient data")

    return pivot_acc, pivot_hall


# ──────────────────────────────────────────────────────────────
#  Hypothesis 3
# ──────────────────────────────────────────────────────────────

def analyze_h3(df: pd.DataFrame) -> pd.DataFrame:
    """
    H3: Larger models demonstrate behaviour closer to human perception.

    Operationalised as: overall accuracy on the full subset (all models
    tested here are large frontier models; if small variants were also
    queried via H3_MODE, they appear as separate rows).

    The model with the highest accuracy best aligns with human ground truth,
    which was collected from human annotators in HallusionBench.
    """
    print("\n" + "=" * 65)
    print("  HYPOTHESIS 3: Larger models align better with human perception")
    print("=" * 65)

    agg = (
        df.groupby("model")
        .agg(
            accuracy=("correct",      "mean"),
            hall_rate=("hallucinated", "mean"),
            n=("correct", "count"),
        )
        .sort_values("accuracy", ascending=False)
    )
    agg["accuracy_%"]  = (agg["accuracy"]  * 100).round(1)
    agg["hall_rate_%"] = (agg["hall_rate"] * 100).round(1)

    # Tag model size if H3_MODE was used (label contains "_large" / "_small")
    def size_tag(label):
        if "_large" in label:
            return "large"
        if "_small" in label:
            return "small"
        return "large (default)"

    agg["size"] = [size_tag(m) for m in agg.index]

    pprint(agg[["size", "accuracy_%", "hall_rate_%", "n"]],
           title="Overall Performance — all models (higher accuracy ≈ closer to human perception)")

    print()
    print("  Verdict:")
    if "_small" in " ".join(df["model"].unique()):
        # Compare large vs small within each family
        for family in ["chatgpt", "gemini"]:
            large = f"{family}_large"
            small = f"{family}_small"
            if large in agg.index and small in agg.index:
                diff = agg.loc[large, "accuracy_%"] - agg.loc[small, "accuracy_%"]
                verdict = "SUPPORTED ✓" if diff > 0 else "NOT supported ✗"
                print(f"    {family:10s}: large={agg.loc[large,'accuracy_%']:.1f}%, "
                      f"small={agg.loc[small,'accuracy_%']:.1f}%,"
                      f"  Δ={diff:+.1f}%  →  H3 {verdict}")
    else:
        best = agg.index[0]
        print(f"    Best-performing model: {best} ({agg.loc[best,'accuracy_%']:.1f}%)")
        print("    (Run with H3_MODE=True in step3 to compare large vs small variants)")

    return agg


# ──────────────────────────────────────────────────────────────
#  Full summary table
# ──────────────────────────────────────────────────────────────

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-model summary combining all key metrics."""
    rows = []
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        row = {"Model": model}

        # Overall
        row["Overall Acc (%)"] = round(sub["correct"].mean() * 100, 1)
        row["Overall Hall (%)"] = round(sub["hallucinated"].mean() * 100, 1)

        # By image type
        for itype in ["illusion", "standard"]:
            s = sub[sub["image_type"] == itype]
            row[f"{itype.title()} Acc (%)"] = (
                round(s["correct"].mean() * 100, 1) if len(s) else "—"
            )

        # By ambiguity
        for level in AMBIG_ORDER:
            s = sub[sub["ambiguity_level"] == level]
            row[f"{level.title()} Ambig Acc (%)"] = (
                round(s["correct"].mean() * 100, 1) if len(s) else "—"
            )

        row["N"] = len(sub)
        rows.append(row)

    return pd.DataFrame(rows).set_index("Model")


# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not Path(RESPONSES_FILE).exists():
        raise FileNotFoundError(
            f"{RESPONSES_FILE} not found. Run step3_query_models.py first."
        )

    df = load_flat_df(RESPONSES_FILE)
    print(f"Loaded {len(df)} scored rows  ({df['exp_id'].nunique()} images,"
          f"  {df['model'].nunique()} models).")

    # ── Run hypothesis analyses ─────────────────────────────────
    h1_pivot              = analyze_h1(df)
    h2_acc, h2_hall       = analyze_h2(df)
    h3_summary            = analyze_h3(df)

    # ── Full summary ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  COMPREHENSIVE SUMMARY TABLE")
    print("=" * 65)
    summary = build_summary(df)
    pprint(summary, title="All metrics per model")

    # ── Save CSVs ───────────────────────────────────────────────
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    df.to_csv(SCORES_CSV, index=False)
    summary.to_csv(SUMMARY_CSV)
    print(f"\n✓ Flat scores saved  → {SCORES_CSV}")
    print(f"✓ Summary table saved → {SUMMARY_CSV}")
    print("  Run step5_generate_report.py to produce charts.")
