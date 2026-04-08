"""
09_pic50_regression.py
Auxiliary pIC50 regression on the subset of compounds with quantitative IC50
measurements. Trains RF (VIF-reduced RDKit) and SVR (Tanimoto ECFP4) on the
same scaffold split as the classifiers. Outputs regression_results.csv and
regression_scatter.png.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR   = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

REGRESSION_CSV  = DATA_DIR / "gra_regression.csv"
VIF_DESC        = {s: DATA_DIR / f"rdkit_desc_vif_reduced_{s}.npy"
                   for s in ["train", "val", "test"]}
ECFP4_PATHS     = {s: DATA_DIR / f"ecfp4_{s}.npy" for s in ["train", "val", "test"]}
SPLIT_CSVS      = {s: DATA_DIR / f"split_{s}.csv"  for s in ["train", "val", "test"]}
VIF_NAMES_TXT   = DATA_DIR / "vif_selected_descriptors.txt"

OUT_RESULTS_CSV = RESULTS_DIR / "regression_results.csv"
OUT_SCATTER_PNG = RESULTS_DIR / "regression_scatter.png"

RANDOM_STATE  = 42
N_ESTIMATORS  = 500
SVR_C_GRID    = [0.1, 1.0, 10.0, 100.0]
SVR_EPS       = 0.1


def tanimoto_kernel(X, Y):
    """Tanimoto kernel via dot-product identity for binary fingerprints."""
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    intersection = X @ Y.T
    union = X.sum(axis=1, keepdims=True) + Y.sum(axis=1, keepdims=True).T - intersection
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        K = np.where(union > 0, intersection / union, 0.0)
    return K.astype(np.float64)


def load_split_smiles(split):
    df = pd.read_csv(SPLIT_CSVS[split])
    df = df[df["canonical_smiles"].notna()].reset_index(drop=True)
    return df["canonical_smiles"].tolist()


def regression_indices(smiles_list, pic50_map):
    """Return (row_indices, pIC50_values) for SMILES present in pic50_map.

    Row indices index into the fingerprint / descriptor arrays for that split.
    """
    idxs, vals = [], []
    for i, smi in enumerate(smiles_list):
        if smi in pic50_map:
            idxs.append(i)
            vals.append(pic50_map[smi])
    return np.array(idxs, dtype=int), np.array(vals, dtype=np.float64)


def impute_median(X_train, X_test):
    """Impute NaN/Inf with training column medians; all-NaN columns → 0."""
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    def _fill(X):
        mask = np.isnan(X) | np.isinf(X)
        return np.where(mask, medians[None, :], X)
    return _fill(X_train), _fill(X_test)


def evaluate(y_true, y_pred, label):
    """Compute RMSE, R², Pearson r and print a summary line."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)
    print(f"[09]   {label:<30}  RMSE={rmse:.3f}  R²={r2:.3f}  r={r:.3f}")
    return {"model": label, "rmse": round(rmse, 4), "r2": round(r2, 4), "pearson_r": round(r, 4)}


def main():

    required = (
        [REGRESSION_CSV, VIF_NAMES_TXT]
        + list(VIF_DESC.values())
        + list(ECFP4_PATHS.values())
        + list(SPLIT_CSVS.values())
    )
    missing = [p for p in required if not p.exists()]
    if missing:
        # gra_regression.csv only exists when NURA contains quantitative IC50 values.
        # The NURA string-label format (act./inact.) produces no regression CSV — skip cleanly.
        if missing == [REGRESSION_CSV]:
            print("[09] gra_regression.csv not found — NURA dataset has no quantitative IC50.")
            print("[09] Skipping pIC50 regression (script 09 requires quantitative data).")
            sys.exit(0)
        print(f"[09] ERROR: missing input files: {[str(p) for p in missing]}")
        print("[09] Run scripts 01–05 first.")
        sys.exit(1)

    reg_df = pd.read_csv(REGRESSION_CSV)
    if reg_df.empty or "pIC50" not in reg_df.columns:
        print("[09] ERROR: gra_regression.csv is empty or missing 'pIC50' column.")
        print("[09] Run script 01 first.")
        sys.exit(1)
    pic50_map = dict(zip(reg_df["canonical_smiles"], reg_df["pIC50"]))
    print(f"[09] pIC50 map: {len(pic50_map):,} compounds with quantitative IC50")

    smiles_train = load_split_smiles("train")
    smiles_test  = load_split_smiles("test")

    train_idx, y_train = regression_indices(smiles_train, pic50_map)
    test_idx,  y_test  = regression_indices(smiles_test,  pic50_map)

    print(f"[09] Regression subset: train={len(train_idx)}  test={len(test_idx)}")

    if len(train_idx) < 10:
        print("[09] ERROR: fewer than 10 training compounds have quantitative IC50. "
              "The regression task requires more data. Exiting.")
        sys.exit(1)
    if len(test_idx) < 5:
        print("[09] WARNING: fewer than 5 test compounds — regression metrics "
              "will be unreliable.")

    results = []

    print("\n[09] ── RF Regressor (VIF-reduced RDKit descriptors) ───")
    X_desc_train_full = np.load(VIF_DESC["train"])
    X_desc_test_full  = np.load(VIF_DESC["test"])

    X_desc_tr = X_desc_train_full[train_idx]
    X_desc_te = X_desc_test_full[test_idx]
    X_desc_tr, X_desc_te = impute_median(X_desc_tr, X_desc_te)

    rf = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_desc_tr, y_train)
    y_pred_rf = rf.predict(X_desc_te)
    results.append(evaluate(y_test, y_pred_rf, "RF_RDKit_VIF"))

    print("\n[09] ── SVR (Tanimoto kernel, ECFP4) ────────────────────")
    X_fp_train_full = np.load(ECFP4_PATHS["train"])
    X_fp_test_full  = np.load(ECFP4_PATHS["test"])

    X_fp_tr = X_fp_train_full[train_idx]
    X_fp_te = X_fp_test_full[test_idx]

    # Scale pIC50 targets for SVR (SVR is sensitive to target scale)
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    K_tr = tanimoto_kernel(X_fp_tr, X_fp_tr)
    K_te = tanimoto_kernel(X_fp_te, X_fp_tr)

    best_c, best_score = SVR_C_GRID[0], np.inf
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    print(f"[09]   Grid search over C={SVR_C_GRID} …")
    for c in SVR_C_GRID:
        svr_cv = SVR(kernel="precomputed", C=c, epsilon=SVR_EPS)
        neg_mse = cross_val_score(
            svr_cv, K_tr, y_train_scaled,
            cv=inner_cv, scoring="neg_mean_squared_error"
        )
        mean_mse = -neg_mse.mean()
        print(f"[09]     C={c:<6}  CV RMSE={np.sqrt(mean_mse):.4f}")
        if mean_mse < best_score:
            best_score = mean_mse
            best_c = c
    print(f"[09]   Selected C={best_c}")

    svr = SVR(kernel="precomputed", C=best_c, epsilon=SVR_EPS)
    svr.fit(K_tr, y_train_scaled)
    y_pred_svr_scaled = svr.predict(K_te)
    y_pred_svr = scaler.inverse_transform(y_pred_svr_scaled.reshape(-1, 1)).ravel()
    results.append(evaluate(y_test, y_pred_svr, "SVR_Tanimoto_ECFP4"))

    print(f"\n[09] ── Regression results (test set, n={len(test_idx)}) ─────")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    results_df.to_csv(OUT_RESULTS_CSV, index=False)
    print(f"[09] Saved regression results → {OUT_RESULTS_CSV}")

    _plot_scatter(y_test, y_pred_rf, y_pred_svr)
    print("[09] Done.")


def _plot_scatter(y_true, y_pred_rf, y_pred_svr):
    """Save predicted vs actual pIC50 scatter plot for both models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, y_pred, label, colour in zip(
        axes,
        [y_pred_rf, y_pred_svr],
        ["RF (VIF-reduced RDKit)", "SVR (Tanimoto, ECFP4)"],
        ["#A23B72", "#2E86AB"],
    ):
        ax.scatter(y_true, y_pred, alpha=0.6, s=30, color=colour, edgecolors="none")
        lo = min(y_true.min(), y_pred.min()) - 0.3
        hi = max(y_true.max(), y_pred.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Perfect fit")
        r2   = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r, _ = pearsonr(y_true, y_pred)
        ax.set_xlabel("Actual pIC50", fontsize=12)
        ax.set_ylabel("Predicted pIC50", fontsize=12)
        ax.set_title(label, fontsize=12)
        ax.text(
            0.05, 0.93,
            f"R²={r2:.2f}  RMSE={rmse:.2f}  r={r:.2f}",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
        )
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "pIC50 Regression — GRα (Scaffold-Split Test Set)",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_SCATTER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[09] Saved scatter plot → {OUT_SCATTER_PNG}")


if __name__ == "__main__":
    main()
