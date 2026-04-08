"""
06_svm_baseline.py
Tanimoto-kernel SVM classifier on ECFP4 fingerprints for GRα classification.
Uses nested cross-validation to pick C, then evaluates on val and test sets.
Outputs results/svm_results.csv and results/svm_pr_curve.npz.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ECFP4_PATHS = {s: DATA_DIR / f"ecfp4_{s}.npy" for s in ["train", "val", "test"]}
SPLIT_CSVS = {s: DATA_DIR / f"split_{s}.csv" for s in ["train", "val", "test"]}
OUT_CSV = RESULTS_DIR / "svm_results.csv"
PR_CURVE_NPZ = RESULTS_DIR / "svm_pr_curve.npz"

RANDOM_STATE = 42
C_GRID = [0.01, 0.1, 1, 10, 100]
OUTER_FOLDS = 5
INNER_FOLDS = 3


def tanimoto_kernel(X, Y):
    """Tanimoto (Jaccard) kernel between two binary matrices.

    Uses the dot-product identity: intersection = X @ Y.T, then
    union = |x| + |y| - intersection. Avoids 3D broadcasting and keeps
    memory O(n*d + m*d + n*m) rather than O(n*m*d).
    """
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)

    intersection = X @ Y.T
    row_sums_X = X.sum(axis=1, keepdims=True)
    row_sums_Y = Y.sum(axis=1, keepdims=True)
    union = row_sums_X + row_sums_Y.T - intersection

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        K = np.where(union > 0, intersection / union, 0.0)
    return K.astype(np.float64)


def load_labels(split):
    df = pd.read_csv(SPLIT_CSVS[split])
    df = df[df["canonical_smiles"].notna()].reset_index(drop=True)
    return df["label"].astype(int).values


def load_ecfp4(split):
    return np.load(ECFP4_PATHS[split])


def nested_cv_select_c(X_train, y_train):
    """Select best C via nested CV using PR AUC as the inner metric.

    Outer loop: StratifiedKFold (OUTER_FOLDS) for an unbiased performance estimate.
    Inner loop: manual grid search (INNER_FOLDS) to pick C per outer fold.
    Returns (best_C, c_per_fold); best_C is the mode across outer folds,
    with median used to break ties.
    """
    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    best_c_per_fold = []
    outer_pr_aucs = []

    print(f"[06]   Nested CV: {OUTER_FOLDS} outer × {INNER_FOLDS} inner folds …")

    for fold_i, (tr_idx, va_idx) in enumerate(outer_cv.split(X_train, y_train)):
        X_tr, X_va = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]

        K_tr = tanimoto_kernel(X_tr, X_tr)

        best_inner_score = -np.inf
        best_c = C_GRID[0]
        for c in C_GRID:
            inner_scores = []
            for in_tr_idx, in_va_idx in inner_cv.split(K_tr, y_tr):
                K_ii_tr = K_tr[np.ix_(in_tr_idx, in_tr_idx)]
                K_ii_va = K_tr[np.ix_(in_va_idx, in_tr_idx)]
                clf = SVC(
                    C=c,
                    kernel="precomputed",
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_STATE,
                )
                clf.fit(K_ii_tr, y_tr[in_tr_idx])
                probs = clf.predict_proba(K_ii_va)[:, 1]
                inner_scores.append(average_precision_score(y_tr[in_va_idx], probs))
            mean_score = np.mean(inner_scores)
            if mean_score > best_inner_score:
                best_inner_score = mean_score
                best_c = c

        K_va_tr = tanimoto_kernel(X_va, X_tr)
        clf_outer = SVC(
            C=best_c,
            kernel="precomputed",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        )
        clf_outer.fit(K_tr, y_tr)
        outer_probs = clf_outer.predict_proba(K_va_tr)[:, 1]
        outer_pr_auc = average_precision_score(y_va, outer_probs)

        best_c_per_fold.append(best_c)
        outer_pr_aucs.append(outer_pr_auc)
        print(
            f"[06]     Fold {fold_i+1}: best C={best_c}  "
            f"inner PR AUC={best_inner_score:.4f}  outer PR AUC={outer_pr_auc:.4f}"
        )

    c_counts = {c: best_c_per_fold.count(c) for c in C_GRID}
    max_count = max(c_counts.values())
    candidates = [c for c, cnt in c_counts.items() if cnt == max_count]
    if len(candidates) > 1:
        print(f"[06]   WARNING: C tie between {candidates}; selecting median.")
    final_best_c = float(np.median(candidates))

    print(f"[06]   C vote counts: {c_counts}")
    print(f"[06]   Selected C = {final_best_c}")
    print(f"[06]   Nested CV PR AUC (mean ± std): "
          f"{np.mean(outer_pr_aucs):.4f} ± {np.std(outer_pr_aucs):.4f}")

    return final_best_c, best_c_per_fold


def main():

    required = list(ECFP4_PATHS.values()) + list(SPLIT_CSVS.values())
    missing = [p for p in required if not p.exists()]
    if missing:
        print(f"[06] ERROR: missing input files: {[str(p) for p in missing]}")
        print("[06] Run scripts 03 and 04 first.")
        sys.exit(1)

    print("[06] Loading ECFP4 fingerprints and labels …")
    X_train = load_ecfp4("train")
    X_val   = load_ecfp4("val")
    X_test  = load_ecfp4("test")
    y_train = load_labels("train")
    y_val   = load_labels("val")
    y_test  = load_labels("test")

    assert X_train.shape[0] == len(y_train), (
        f"Train size mismatch: {X_train.shape[0]} fingerprints vs {len(y_train)} labels"
    )
    assert X_val.shape[0] == len(y_val), (
        f"Val size mismatch: {X_val.shape[0]} fingerprints vs {len(y_val)} labels"
    )
    assert X_test.shape[0] == len(y_test), (
        f"Test size mismatch: {X_test.shape[0]} fingerprints vs {len(y_test)} labels"
    )

    print(f"[06]   Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  "
          f"Test: {X_test.shape[0]:,}")
    print(f"[06]   Train class balance: "
          f"{(y_train==1).sum()} active / {(y_train==0).sum()} inactive")

    best_c, c_per_fold = nested_cv_select_c(X_train, y_train)

    print(f"\n[06] Training final SVM on full training set (C={best_c}) …")
    K_train = tanimoto_kernel(X_train, X_train)
    K_val   = tanimoto_kernel(X_val,   X_train)
    K_test  = tanimoto_kernel(X_test,  X_train)

    final_clf = SVC(
        C=best_c,
        kernel="precomputed",
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_STATE,
    )
    final_clf.fit(K_train, y_train)

    val_probs  = final_clf.predict_proba(K_val)[:, 1]
    test_probs = final_clf.predict_proba(K_test)[:, 1]
    test_preds = final_clf.predict(K_test)

    val_pr_auc = average_precision_score(y_val,  val_probs)
    pr_auc     = average_precision_score(y_test, test_probs)
    mcc        = matthews_corrcoef(y_test, test_preds)

    precision, recall, thresholds = precision_recall_curve(y_test, test_probs)
    np.savez(
        PR_CURVE_NPZ,
        precision=precision,
        recall=recall,
        thresholds=thresholds,
        y_test=y_test,
        y_prob=test_probs,
    )

    print(f"\n[06] ── Results ────────────────────────────────────")
    print(f"[06]   Validation PR AUC : {val_pr_auc:.4f}")
    print(f"[06]   Test PR AUC       : {pr_auc:.4f}")
    print(f"[06]   Test MCC          : {mcc:.4f}")
    print(f"[06] ──────────────────────────────────────────────")

    results_df = pd.DataFrame([{
        "model":      "SVM_Tanimoto_ECFP4",
        "pr_auc":     round(pr_auc, 4),
        "mcc":        round(mcc, 4),
        "best_C":     best_c,
        "val_pr_auc": round(val_pr_auc, 4),
    }])
    results_df.to_csv(OUT_CSV, index=False)
    print(f"[06] Saved results → {OUT_CSV}")
    print("[06] Done.")


if __name__ == "__main__":
    main()
