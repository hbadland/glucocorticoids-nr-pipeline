"""
05_vif_analysis.py
Iterative VIF feature selection on the RDKit descriptor matrix. Removes
zero-variance and NaN columns first, then drops the highest-VIF descriptor
repeatedly until all VIFs are below 10. Outputs reduced arrays for all splits.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

TRAIN_NPY = DATA_DIR / "rdkit_desc_train.npy"
VAL_NPY   = DATA_DIR / "rdkit_desc_val.npy"
TEST_NPY  = DATA_DIR / "rdkit_desc_test.npy"
DESC_NAMES_TXT = DATA_DIR / "descriptor_names.txt"

VIF_THRESHOLD = 10.0


def compute_vif_all(X):
    """Compute VIF for every column of X via correlation matrix inversion.

    Uses the identity VIF_i = (R⁻¹)ᵢᵢ — a single matrix inversion rather
    than p separate regressions. Falls back to column-wise OLS if R is singular.
    X must be NaN/Inf-free. Zero-variance columns receive VIF=inf.
    """
    n, p = X.shape
    vifs = np.full(p, np.inf)

    # Columns with zero variance can't be standardised — they stay inf
    stds = X.std(axis=0, ddof=1)
    valid = stds > 1e-10
    if not valid.any():
        return vifs

    X_v = X[:, valid]
    X_z = (X_v - X_v.mean(axis=0)) / stds[valid]
    R = (X_z.T @ X_z) / (n - 1)

    try:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            R_inv = np.linalg.inv(R)
        # Values < 1 can appear from numerical noise on near-singular matrices
        vifs_valid = np.clip(np.diag(R_inv), 1.0, np.inf)
    except np.linalg.LinAlgError:
        vifs_valid = np.full(valid.sum(), np.inf)
        for i in range(X_z.shape[1]):
            y = X_z[:, i]
            others = np.delete(X_z, i, axis=1)
            try:
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    coef, *_ = np.linalg.lstsq(others, y, rcond=None)
                ss_res = np.sum((y - others @ coef) ** 2)
                ss_tot = np.sum((y - y.mean()) ** 2)
                r2 = np.clip(1.0 - ss_res / max(ss_tot, 1e-15), 0.0, 1.0 - 1e-10)
                vifs_valid[i] = 1.0 / (1.0 - r2)
            except Exception:
                vifs_valid[i] = np.inf

    vifs[valid] = vifs_valid
    return vifs


def iterative_vif_selection(X, names, threshold=VIF_THRESHOLD):
    """Remove the highest-VIF descriptor iteratively until all VIFs < threshold.

    Returns (X_reduced, surviving_names, surviving_indices) where indices are
    column positions in the X passed in — map back to original columns in caller.
    """
    orig_indices = np.arange(X.shape[1])
    names = list(names)

    for iteration in range(1, X.shape[1] + 1):
        if X.shape[1] <= 1:
            print("[05]   Only 1 descriptor remaining; stopping.")
            break
        vifs = compute_vif_all(X)
        max_vif = vifs.max()
        print(f"[05]   Iter {iteration:>3}: {X.shape[1]:>4} descriptors, "
              f"max VIF = {max_vif:.2f}", end="")
        if max_vif < threshold:
            print("  ← below threshold, stopping.")
            break
        worst = int(np.argmax(vifs))
        print(f"  → removing '{names[worst]}' (VIF={max_vif:.2f})")
        orig_indices = np.delete(orig_indices, worst)
        names.pop(worst)
        X = np.delete(X, worst, axis=1)

    return X, names, orig_indices


def main():

    for path in (TRAIN_NPY, DESC_NAMES_TXT):
        if not path.exists():
            print(f"[05] ERROR: {path} not found. Run 04_generate_representations.py first.")
            sys.exit(1)

    X = np.load(TRAIN_NPY)
    names = DESC_NAMES_TXT.read_text().strip().splitlines()
    n_original = X.shape[1]

    print(f"[05] Input: {X.shape[0]} samples × {n_original} descriptors")
    assert X.shape[1] == len(names), (
        f"[05] Shape mismatch: {X.shape[1]} columns vs {len(names)} names"
    )

    # Track original column indices as a numpy array — boolean mask operations
    # keep this in sync without manual list comprehension chaining.
    orig = np.arange(n_original)

    keep = X.std(axis=0, ddof=1) > 1e-10
    n_zv = int((~keep).sum())
    X, names, orig = X[:, keep], [n for n, k in zip(names, keep) if k], orig[keep]
    print(f"[05] Removed zero-variance : {n_zv:>4}  → {X.shape[1]} remaining")

    # Conservative — a single bad value across any compound drops the whole column.
    # The alternative is imputation, done in script 07.
    keep = ~np.any(np.isnan(X) | np.isinf(X), axis=0)
    n_nan = int((~keep).sum())
    X, names, orig = X[:, keep], [n for n, k in zip(names, keep) if k], orig[keep]
    print(f"[05] Removed NaN/Inf       : {n_nan:>4}  → {X.shape[1]} remaining")

    print(f"\n[05] Iterative VIF selection (threshold={VIF_THRESHOLD}) …")
    X, final_names, vif_kept = iterative_vif_selection(X, names)
    final_indices = orig[vif_kept].tolist()
    n_removed_vif = len(names) - len(final_names)

    print(f"\n[05] ── Summary ────────────────────────────────────")
    print(f"[05]   Original              : {n_original:>4}")
    print(f"[05]   Removed (zero-var)    : {n_zv:>4}")
    print(f"[05]   Removed (NaN/Inf)     : {n_nan:>4}")
    print(f"[05]   Removed (VIF > {VIF_THRESHOLD:.0f})   : {n_removed_vif:>4}")
    print(f"[05]   Surviving             : {len(final_names):>4}")
    print(f"[05] ───────────────────────────────────────────────")

    (DATA_DIR / "vif_selected_descriptors.txt").write_text("\n".join(final_names))
    print(f"\n[05] Wrote vif_selected_descriptors.txt")

    for split in ["train", "val", "test"]:
        src = DATA_DIR / f"rdkit_desc_{split}.npy"
        dst = DATA_DIR / f"rdkit_desc_vif_reduced_{split}.npy"
        if not src.exists():
            print(f"[05] WARNING: {src} not found — skipping.")
            continue
        arr = np.load(src)
        assert arr.shape[1] == n_original, (
            f"[05] {split} array has {arr.shape[1]} columns, expected {n_original}. "
            f"Rerun 04_generate_representations.py."
        )
        np.save(dst, arr[:, final_indices])
        print(f"[05] Wrote {split}: ({arr.shape[0]}, {len(final_indices)}) → {dst.name}")

    print("[05] Done.")


if __name__ == "__main__":
    main()
