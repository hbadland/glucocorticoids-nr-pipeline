"""
08_results_summary.py
Loads model_results.csv and produces a comparison table, a PR curve figure
(results/pr_curves.png), and a feature importance bar chart
(results/feature_importance.png).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

MODEL_RESULTS_CSV = RESULTS_DIR / "model_results.csv"
RF_IMPORTANCE_CSV = RESULTS_DIR / "rf_feature_importance.csv"
SVM_PR_NPZ        = RESULTS_DIR / "svm_pr_curve.npz"
RF_PR_NPZ         = RESULTS_DIR / "rf_pr_curve.npz"

OUT_PR_FIG  = RESULTS_DIR / "pr_curves.png"
OUT_IMP_FIG = RESULTS_DIR / "feature_importance.png"

# Ramaprasad et al. (2022): SVM + Morgan fingerprints on NURA GRα — PR AUC = 0.80.
RAMAPRASAD_BASELINE = 0.80

# Valsecchi et al. (2022): J. Chemometrics, 36, e3325.
# This paper does NOT report PR AUC. Their primary metric is NER
# (non-error rate = mean of sensitivity and specificity), evaluated on
# a stratified random split (not scaffold split). For the GR binding
# single-task RF, they report NER = 97.9% on the test set (Table 2).
# Direct PR AUC comparison is not possible due to metric incompatibility.
# VALSECCHI_BASELINE is therefore set to None — the Ramaprasad et al.
# PR AUC of 0.80 remains the sole quantitative benchmark.
VALSECCHI_BASELINE = None

COLOUR_SVM  = "#2E86AB"  # blue
COLOUR_RF   = "#A23B72"  # magenta
COLOUR_BASE = "#999999"  # grey for baseline

TOP_N_DESCRIPTORS = 20
RANK_DISAGREEMENT_THRESHOLD = 10


def print_results_table(results_df):
    print("\n[08] ══════════════════════════════════════════════════")
    print("[08]   MODEL PERFORMANCE COMPARISON (Test Set)")
    print("[08] ══════════════════════════════════════════════════")
    header = f"{'Model':<30} {'PR AUC':>8} {'MCC':>8} {'Val PR AUC':>12}"
    print(f"[08]   {header}")
    print(f"[08]   {'-'*62}")

    for _, row in results_df.iterrows():
        # pr_auc may be np.nan (RF row) or a float — guard against non-numeric
        try:
            pr_auc_str = f"{float(row['pr_auc']):>8.4f}"
            mcc_str    = f"{float(row['mcc']):>8.4f}"
            val_str    = f"{float(row['val_pr_auc']):>12.4f}"
        except (ValueError, TypeError):
            pr_auc_str = f"{'N/A':>8}"
            mcc_str    = f"{'N/A':>8}"
            val_str    = f"{'N/A':>12}"
        print(f"[08]   {row['model']:<30} {pr_auc_str} {mcc_str} {val_str}")

    print(f"[08]   {'Ramaprasad et al. (2022)':<30} "
          f"{RAMAPRASAD_BASELINE:>8.2f} {'—':>8} {'—':>12}")
    if VALSECCHI_BASELINE is not None:
        print(f"[08]   {'Valsecchi et al. (2022)':<30} "
              f"{VALSECCHI_BASELINE:>8.2f} {'—':>8} {'—':>12}")
    else:
        print(f"[08]   {'Valsecchi et al. (2022)':<30} "
              f"{'(NER only)':>10} {'—':>8} {'—':>12}")
    print(f"[08]   {'-'*62}")

    svm_row = results_df[results_df["model"].str.contains("SVM", case=False)]
    rf_row  = results_df[results_df["model"].str.contains("RF",  case=False)]

    baselines = [("Ramaprasad", RAMAPRASAD_BASELINE)]
    if VALSECCHI_BASELINE is not None:
        baselines.append(("Valsecchi", VALSECCHI_BASELINE))

    for model_label, subset in [("SVM", svm_row), ("RF ", rf_row)]:
        if subset.empty:
            continue
        try:
            pr = float(subset.iloc[0]["pr_auc"])
        except (ValueError, TypeError):
            continue
        for base_label, base_val in baselines:
            delta = pr - base_val
            print(f"[08]   {model_label} vs {base_label:<12}: {delta:+.4f}")

    print("[08] ══════════════════════════════════════════════════\n")


def plot_pr_curves(results_df):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    plotted_any = False

    if SVM_PR_NPZ.exists():
        data = np.load(SVM_PR_NPZ)
        svm_auc = average_precision_score(data["y_test"], data["y_prob"])
        ax.plot(
            data["recall"], data["precision"],
            color=COLOUR_SVM, lw=2,
            label=f"SVM (Tanimoto, ECFP4)  PR AUC = {svm_auc:.3f}",
        )
        plotted_any = True
    else:
        print("[08]   WARNING: svm_pr_curve.npz not found; SVM curve absent.")

    if RF_PR_NPZ.exists():
        data = np.load(RF_PR_NPZ)
        rf_auc = average_precision_score(data["y_test"], data["y_prob"])
        ax.plot(
            data["recall"], data["precision"],
            color=COLOUR_RF, lw=2,
            label=f"RF (RDKit VIF-reduced)  PR AUC = {rf_auc:.3f}",
        )
        plotted_any = True
    else:
        print("[08]   WARNING: rf_pr_curve.npz not found; RF curve absent.")

    ax.axhline(
        y=RAMAPRASAD_BASELINE,
        color=COLOUR_BASE, linestyle="--", lw=1.5,
        label=f"Ramaprasad et al. (2022)  PR AUC = {RAMAPRASAD_BASELINE:.2f}",
    )
    if VALSECCHI_BASELINE is not None:
        ax.axhline(
            y=VALSECCHI_BASELINE,
            color=COLOUR_BASE, linestyle=":", lw=1.5,
            label=f"Valsecchi et al. (2022)  PR AUC = {VALSECCHI_BASELINE:.2f}",
        )

    if not plotted_any:
        ax.text(
            0.5, 0.5,
            "Run scripts 06 and 07 first\nto populate PR curve data",
            ha="center", va="center",
            transform=ax.transAxes,
            fontsize=12, color="grey",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title(
        "Precision-Recall Curves — GRα Classification (Scaffold-Split Test Set)",
        fontsize=12, pad=10,
    )
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PR_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[08] Saved PR curves figure → {OUT_PR_FIG}")


def plot_feature_importance(importance_df):
    """Bar chart of top N descriptors by Gini with permutation importance overlaid.

    Descriptors with a rank disagreement > RANK_DISAGREEMENT_THRESHOLD between
    Gini and permutation ranks are flagged with a star annotation.
    """
    import matplotlib.pyplot as plt

    # Reverse so rank 1 appears at the top
    top_df = importance_df.head(TOP_N_DESCRIPTORS).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top_df))

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(
        y_pos, top_df["gini_importance"],
        color=COLOUR_RF, alpha=0.75,
        label="Gini importance", height=0.6,
    )
    ax.errorbar(
        top_df["permutation_importance_mean"], y_pos,
        xerr=top_df["permutation_importance_std"],
        fmt="D", color=COLOUR_SVM, markersize=5,
        linewidth=1.2, capsize=3,
        label=f"Permutation importance (±1 SD, val set)",
        zorder=5,
    )

    # Compute label offset once — avoids repeated get_xlim() calls in loop
    ax.autoscale_view()
    x_offset = ax.get_xlim()[1] * 0.02

    for i, (_, row) in enumerate(top_df.iterrows()):
        if row["rank_disagreement_flag"]:
            ax.text(
                x_offset, y_pos[i],
                f"  ★ rank Δ>{RANK_DISAGREEMENT_THRESHOLD}",
                va="center", fontsize=7, color="darkorange",
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["descriptor"], fontsize=9)
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(
        f"Top {TOP_N_DESCRIPTORS} Descriptors — "
        f"Random Forest on GRα (VIF-reduced RDKit)",
        fontsize=12, pad=10,
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)

    x_max = top_df["gini_importance"].max()
    for bar, (_, row) in zip(bars, top_df.iterrows()):
        ax.text(
            bar.get_width() + max(x_max * 0.01, 0.0001),
            bar.get_y() + bar.get_height() / 2,
            f"#{int(row['gini_rank'])}",
            va="center", fontsize=7, color="dimgrey",
        )

    fig.tight_layout()
    fig.savefig(OUT_IMP_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[08] Saved feature importance figure → {OUT_IMP_FIG}")


def main():
    import matplotlib
    matplotlib.use("Agg")

    print("[08] Loading model results …")

    if MODEL_RESULTS_CSV.exists():
        results_df = pd.read_csv(MODEL_RESULTS_CSV)
        print(f"[08]   Loaded {len(results_df)} model row(s) from {MODEL_RESULTS_CSV}")
        print_results_table(results_df)
    else:
        print("[08]   model_results.csv not found — run scripts 06 and 07 first.")
        print("[08]   Skipping comparison table.")
        results_df = pd.DataFrame()

    print("[08] Generating PR curve figure …")
    plot_pr_curves(results_df)

    print("[08] Generating feature importance figure …")
    if RF_IMPORTANCE_CSV.exists():
        importance_df = pd.read_csv(RF_IMPORTANCE_CSV)
        plot_feature_importance(importance_df)
    else:
        print(
            "[08]   rf_feature_importance.csv not found — "
            "skipping feature importance figure.\n"
            "[08]   Run script 07 first."
        )

    print("[08] Done.")


if __name__ == "__main__":
    main()
