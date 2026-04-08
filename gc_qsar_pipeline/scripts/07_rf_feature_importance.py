"""
07_rf_feature_importance.py
Random Forest classifier on VIF-reduced RDKit descriptors with Gini and
permutation importance analysis. Appends results to results/model_results.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

VIF_DESC = {
    s: DATA_DIR / f"rdkit_desc_vif_reduced_{s}.npy" for s in ["train", "val", "test"]
}
SPLIT_CSVS = {s: DATA_DIR / f"split_{s}.csv" for s in ["train", "val", "test"]}
VIF_NAMES_TXT = DATA_DIR / "vif_selected_descriptors.txt"

SVM_RESULTS_CSV = RESULTS_DIR / "svm_results.csv"
MODEL_RESULTS_CSV = RESULTS_DIR / "model_results.csv"
RF_IMPORTANCE_CSV = RESULTS_DIR / "rf_feature_importance.csv"
RF_PR_CURVE_NPZ = RESULTS_DIR / "rf_pr_curve.npz"

RANDOM_STATE = 42
N_ESTIMATORS = 500
N_PERM_REPEATS = 10
RANK_DISAGREEMENT_THRESHOLD = 10


def load_labels(split):
    df = pd.read_csv(SPLIT_CSVS[split])
    df = df[df["canonical_smiles"].notna()].reset_index(drop=True)
    return df["label"].astype(int).values


def load_vif_desc(split):
    return np.load(VIF_DESC[split])


def impute_with_train_median(X_train, X_val, X_test):
    """Impute NaN/Inf with column medians from training data only.

    Medians are derived from training to prevent data leakage into val/test.
    All-NaN columns receive a median of 0.0.
    """
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    def _fill(X):
        nan_mask = np.isnan(X) | np.isinf(X)
        return np.where(nan_mask, medians[None, :], X)

    return _fill(X_train), _fill(X_val), _fill(X_test)


def build_importance_dataframe(descriptor_names, gini_importances, perm_mean, perm_std):
    """Build a ranked feature importance DataFrame sorted by Gini rank.

    Flags top-20 Gini descriptors whose permutation rank differs by more than
    RANK_DISAGREEMENT_THRESHOLD — Gini can be biased toward high-cardinality features.
    """
    n = len(descriptor_names)
    gini_rank = np.empty(n, dtype=int)
    perm_rank = np.empty(n, dtype=int)

    for rank_pos, idx in enumerate(np.argsort(-gini_importances)):
        gini_rank[idx] = rank_pos + 1
    for rank_pos, idx in enumerate(np.argsort(-perm_mean)):
        perm_rank[idx] = rank_pos + 1

    rank_diff = np.abs(gini_rank - perm_rank)
    flag = (rank_diff > RANK_DISAGREEMENT_THRESHOLD) & (gini_rank <= 20)

    df = pd.DataFrame({
        "descriptor":                  descriptor_names,
        "gini_importance":             gini_importances,
        "gini_rank":                   gini_rank,
        "permutation_importance_mean": perm_mean,
        "permutation_importance_std":  perm_std,
        "permutation_rank":            perm_rank,
        "rank_difference":             rank_diff,
        "rank_disagreement_flag":      flag,
    })
    return df.sort_values("gini_rank").reset_index(drop=True)


def main():

    required = list(VIF_DESC.values()) + list(SPLIT_CSVS.values()) + [VIF_NAMES_TXT]
    missing = [p for p in required if not p.exists()]
    if missing:
        print(f"[07] ERROR: missing input files: {[str(p) for p in missing]}")
        print("[07] Run scripts 03, 04, and 05 first.")
        sys.exit(1)

    print("[07] Loading VIF-reduced descriptors and labels …")
    X_train = load_vif_desc("train")
    X_val   = load_vif_desc("val")
    X_test  = load_vif_desc("test")
    y_train = load_labels("train")
    y_val   = load_labels("val")
    y_test  = load_labels("test")

    descriptor_names = VIF_NAMES_TXT.read_text().strip().splitlines()

    print(f"[07]   Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
    print(f"[07]   Descriptors: {len(descriptor_names)}")

    assert X_train.shape[1] == len(descriptor_names), (
        f"[07] Shape mismatch: {X_train.shape[1]} cols vs {len(descriptor_names)} names"
    )
    assert X_val.shape[1] == len(descriptor_names), (
        f"[07] Val shape mismatch: {X_val.shape[1]} cols vs {len(descriptor_names)} names"
    )
    assert X_test.shape[1] == len(descriptor_names), (
        f"[07] Test shape mismatch: {X_test.shape[1]} cols vs {len(descriptor_names)} names"
    )

    assert X_train.shape[0] == len(y_train), (
        f"[07] Train row mismatch: {X_train.shape[0]} vs {len(y_train)} labels"
    )
    assert X_val.shape[0] == len(y_val), (
        f"[07] Val row mismatch: {X_val.shape[0]} vs {len(y_val)} labels"
    )
    assert X_test.shape[0] == len(y_test), (
        f"[07] Test row mismatch: {X_test.shape[0]} vs {len(y_test)} labels"
    )

    print("[07] Imputing residual NaN/Inf with training-set column medians …")
    X_train, X_val, X_test = impute_with_train_median(X_train, X_val, X_test)

    print(f"[07] Training RandomForestClassifier "
          f"(n_estimators={N_ESTIMATORS}, balanced, seed={RANDOM_STATE}) …")
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    print("[07]   Training complete.")

    gini_imp = rf.feature_importances_

    print(f"[07] Computing permutation importance on validation set "
          f"(n_repeats={N_PERM_REPEATS}) …")
    perm_result = permutation_importance(
        rf,
        X_val,
        y_val,
        n_repeats=N_PERM_REPEATS,
        random_state=RANDOM_STATE,
        scoring="average_precision",
        n_jobs=-1,
    )

    importance_df = build_importance_dataframe(
        descriptor_names, gini_imp, perm_result.importances_mean, perm_result.importances_std
    )
    importance_df.to_csv(RF_IMPORTANCE_CSV, index=False)
    print(f"[07] Saved feature importances → {RF_IMPORTANCE_CSV}")

    print("\n[07] ── Top 10 descriptors by Gini importance ────────")
    for _, row in importance_df.head(10).iterrows():
        flag_str = " ← RANK DISAGREEMENT" if row["rank_disagreement_flag"] else ""
        print(
            f"[07]   {row['gini_rank']:>3}. {row['descriptor']:<35} "
            f"Gini={row['gini_importance']:.4f}  "
            f"Perm={row['permutation_importance_mean']:.4f}"
            f"±{row['permutation_importance_std']:.4f}"
            f"{flag_str}"
        )
    n_flagged = importance_df.head(20)["rank_disagreement_flag"].sum()
    print(f"[07]   Rank disagreements (|Δrank| > {RANK_DISAGREEMENT_THRESHOLD}) "
          f"in top 20: {n_flagged}")
    print("[07] ──────────────────────────────────────────────────\n")

    # GRα SAR check: are lipophilicity, TPSA, and steric volume descriptors
    # present in the top 20 by Gini rank?  The methodology predicts these should
    # rank highly if the model is capturing the known C16/C17 SAR (reduced MR
    # cross-reactivity correlates with logP, TPSA, and steric bulk at those positions).
    # Failure to appear is also informative — see methodology discussion.
    SAR_DESCRIPTORS = {
        "lipophilicity": ["MolLogP", "SlogP_VSA", "PEOE_VSA"],
        "TPSA / polarity": ["TPSA", "LabuteASA"],
        "steric / volume": ["MolMR", "SMR_VSA1", "SMR_VSA2", "SMR_VSA3",
                            "SMR_VSA4", "SMR_VSA5", "SMR_VSA6",
                            "EState_VSA1", "EState_VSA2"],
    }
    top20_names = set(importance_df.head(20)["descriptor"].tolist())
    print("[07] ── GRα SAR descriptor check (top 20 Gini) ───────")
    any_found = False
    for category, descriptors in SAR_DESCRIPTORS.items():
        hits = [d for d in descriptors if d in top20_names]
        if hits:
            print(f"[07]   {category:<22}: PRESENT — {hits}")
            any_found = True
        else:
            print(f"[07]   {category:<22}: absent  (looked for: {descriptors})")
    if any_found:
        print("[07]   → SAR-relevant descriptors present; consistent with C16/C17 "
              "lipophilicity and steric bulk driving GRα selectivity.")
    else:
        print("[07]   → No SAR-relevant descriptors in top 20. Possible causes: "
              "insufficient label resolution for selectivity tasks in NURA, "
              "or descriptor coverage gaps. See methodology discussion.")
    print("[07] ──────────────────────────────────────────────────\n")

    val_probs  = rf.predict_proba(X_val)[:, 1]
    test_probs = rf.predict_proba(X_test)[:, 1]
    test_preds = rf.predict(X_test)

    val_pr_auc = average_precision_score(y_val,  val_probs)
    pr_auc     = average_precision_score(y_test, test_probs)
    mcc        = matthews_corrcoef(y_test, test_preds)

    precision, recall, thresholds = precision_recall_curve(y_test, test_probs)
    np.savez(
        RF_PR_CURVE_NPZ,
        precision=precision,
        recall=recall,
        thresholds=thresholds,
        y_test=y_test,
        y_prob=test_probs,
    )

    print(f"[07] ── Test results ──────────────────────────────────")
    print(f"[07]   Validation PR AUC : {val_pr_auc:.4f}")
    print(f"[07]   Test PR AUC       : {pr_auc:.4f}")
    print(f"[07]   Test MCC          : {mcc:.4f}")
    print(f"[07] ──────────────────────────────────────────────────")

    if SVM_RESULTS_CSV.exists():
        existing_df = pd.read_csv(SVM_RESULTS_CSV)
    else:
        print("[07] WARNING: svm_results.csv not found; creating model_results.csv from scratch.")
        existing_df = pd.DataFrame(columns=["model", "pr_auc", "mcc", "best_C", "val_pr_auc"])

    rf_row = pd.DataFrame([{
        "model":      "RF_RDKit_VIF",
        "pr_auc":     round(pr_auc, 4),
        "mcc":        round(mcc, 4),
        "best_C":     np.nan,
        "val_pr_auc": round(val_pr_auc, 4),
    }])

    combined_df = pd.concat([existing_df, rf_row], ignore_index=True)
    combined_df.to_csv(MODEL_RESULTS_CSV, index=False)
    print(f"[07] Saved combined model results → {MODEL_RESULTS_CSV}")
    print("[07] Done.")

    # Year 2 scope — not implemented in this repository
    # GNN-based feature importance (attention weights, GradCAM on molecular graphs)


if __name__ == "__main__":
    main()
