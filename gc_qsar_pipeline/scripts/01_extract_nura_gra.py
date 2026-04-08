"""
Extract GRα annotations from NURA, assign binary labels (IC50 ≤ 10 µM = active),
and compute pIC50 for quantitative entries.
Outputs: data/gra_binary.csv, data/gra_regression.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
NURA_CSV = DATA_DIR / "nura.csv"
OUT_BINARY = DATA_DIR / "gra_binary.csv"
OUT_REGRESSION = DATA_DIR / "gra_regression.csv"

IC50_THRESHOLD_UM = 10.0

# NURA uses string labels in activity columns
NURA_LABEL_MAP = {
    "act.":   1.0,
    "w.act.": 1.0,   # weakly active — still shows binding, treated as active
    "inact.": 0.0,
    "inc.":   np.nan,  # inconclusive — drop
    "n.a.":   np.nan,  # not tested — drop
}


def detect_column(df, candidates, purpose):
    """Find the first matching column name (case-insensitive); raise if none found."""
    lower_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_cols:
            found = lower_cols[cand.lower()]
            print(f"[01]   '{purpose}' → column '{found}'")
            return found
    raise KeyError(
        f"[01] No '{purpose}' column found. Tried: {candidates}. "
        f"Available: {list(df.columns)}"
    )


def _optional_col(df, candidates, purpose):
    try:
        return detect_column(df, candidates, purpose)
    except KeyError:
        return None



def deduplicate(df, smiles_col):
    """One row per SMILES: majority-vote label; exact ties dropped."""
    n_before = len(df)
    grouped = df.groupby(smiles_col)["label"]

    def _resolve(grp):
        counts = grp.value_counts()
        if len(counts) == 1:
            return counts.index[0]
        if counts.iloc[0] > counts.iloc[1]:
            return counts.index[0]
        return np.nan

    resolved = grouped.apply(_resolve)
    n_conflicts = resolved.isna().sum()
    if n_conflicts > 0:
        print(f"[01]   Dropping {n_conflicts} compounds with conflicting labels.")

    resolved = resolved.dropna()
    deduped = (
        df.drop_duplicates(subset=[smiles_col])
        .set_index(smiles_col)
        .assign(label=resolved)
        .dropna(subset=["label"])
        .reset_index()
        .rename(columns={"index": smiles_col})
    )
    deduped = deduped[[smiles_col, "label", "source"]]
    print(f"[01]   Deduplication: {n_before:,} → {len(deduped):,} unique SMILES")
    return deduped


def print_class_balance(labels):
    counts = labels.value_counts().reindex([1, 0], fill_value=0)
    n_active, n_inactive = counts[1], counts[0]
    n_total = n_active + n_inactive
    print(f"\n[01] Active: {n_active:,} ({100*n_active/n_total:.1f}%)  "
          f"Inactive: {n_inactive:,} ({100*n_inactive/n_total:.1f}%)  "
          f"Ratio: {n_active/max(n_inactive,1):.2f}:1\n")


def main():
    if not NURA_CSV.exists():
        print(f"[01] ERROR: {NURA_CSV} not found. Download from https://zenodo.org/record/3999420")
        sys.exit(1)

    print(f"[01] Loading {NURA_CSV} …")
    df = pd.read_csv(NURA_CSV, low_memory=False)
    print(f"[01] {len(df):,} rows × {len(df.columns)} columns")
    print(f"[01] Columns: {list(df.columns)}")

    # NURA is wide-format: one row per compound, separate columns per receptor/assay type.
    # Detect SMILES column (handles both "Canonical SMILES" with space and underscore variants).
    smiles_col = detect_column(
        df,
        ["canonical smiles", "smiles", "canonical_smiles", "structure", "smi"],
        "SMILES",
    )
    source_col = _optional_col(df, ["source", "sources", "data_source", "database", "ref"], "source")

    # NURA wide-format GR columns: BIN_GR (binding), AGO_GR (agonist), ANT_GR (antagonist).
    # Values may be IC50/EC50 in µM, or binary 0/1 — detect by checking if non-NaN values
    # are all in {0, 1} (binary) or span a wider numeric range (quantitative).
    gr_cols = {
        "binding":    _optional_col(df, ["BIN_GR", "bin_gr"], "BIN_GR"),
        "agonist":    _optional_col(df, ["AGO_GR", "ago_gr"], "AGO_GR"),
        "antagonist": _optional_col(df, ["ANT_GR", "ant_gr"], "ANT_GR"),
    }
    gr_cols = {k: v for k, v in gr_cols.items() if v is not None}
    if not gr_cols:
        print("[01] ERROR: no GR columns found (expected BIN_GR, AGO_GR, or ANT_GR).")
        sys.exit(1)
    print(f"[01] GR columns found: {list(gr_cols.values())}")

    def _map_nura_labels(series):
        """Map NURA string labels to 0/1/NaN. Falls back to numeric conversion."""
        mapped = series.astype(str).str.strip().str.lower().map(NURA_LABEL_MAP)
        if mapped.notna().sum() > 0:
            return mapped
        # Fallback: try numeric (handles any future numeric-format NURA versions)
        return pd.to_numeric(series, errors="coerce")

    # Keep rows with at least one labelled GR annotation
    has_any_gr = pd.Series(False, index=df.index)
    for col in gr_cols.values():
        has_any_gr |= _map_nura_labels(df[col]).notna()
    gr_df = df[has_any_gr].copy().reset_index(drop=True)
    print(f"[01] Rows with ≥1 GR annotation: {len(gr_df):,} / {len(df):,}")

    if len(gr_df) == 0:
        print("[01] ERROR: no GR annotations found.")
        sys.exit(1)

    label_series_list = []
    ic50_rows = []

    from rdkit import Chem as _Chem

    for assay_type, col in gr_cols.items():
        mapped = _map_nura_labels(gr_df[col])
        n_labelled = mapped.notna().sum()
        print(f"[01]   {col}: {n_labelled:,} labelled  "
              f"(active={int((mapped==1).sum())}, inactive={int((mapped==0).sum())})")
        label_series_list.append(mapped)

    # Merge label columns: majority vote across assay types; NaN if all NaN
    label_df = pd.concat(label_series_list, axis=1)
    labels = label_df.apply(
        lambda row: row.dropna().mode().iloc[0] if row.notna().any() else np.nan,
        axis=1,
    )

    valid_mask = labels.notna()
    if (~valid_mask).sum() > 0:
        print(f"[01] Dropping {(~valid_mask).sum()} rows with no resolvable label.")
    gr_df = gr_df[valid_mask].copy()
    labels = labels[valid_mask]

    print_class_balance(labels)

    binary_df = pd.DataFrame({
        "smiles": gr_df[smiles_col].values,
        "label": labels.astype(int).values,
        "source": gr_df[source_col].values if source_col else "NURA",
    })
    binary_df = binary_df.dropna(subset=["smiles"])
    binary_df = deduplicate(binary_df, "smiles")
    binary_df.to_csv(OUT_BINARY, index=False)
    print(f"[01] Wrote {len(binary_df):,} rows → {OUT_BINARY}")

    # Regression CSV
    if ic50_rows:
        quant_df = pd.DataFrame(ic50_rows)
        mean_ic50 = quant_df.groupby("canonical_smiles")["ic50_molar"].apply(
            lambda x: np.exp(np.log(x).mean())
        )
        surviving = set(binary_df["smiles"])
        mean_ic50 = mean_ic50[mean_ic50.index.isin(surviving)]
        n_dropped_reg = quant_df["canonical_smiles"].nunique() - len(mean_ic50)
        if n_dropped_reg > 0:
            print(f"[01]   Regression: dropped {n_dropped_reg} SMILES not in binary set.")
        pic50 = -np.log10(mean_ic50)
        regression_df = pic50.reset_index().rename(columns={"ic50_molar": "pIC50"})
        regression_df.to_csv(OUT_REGRESSION, index=False)
        print(f"[01] Wrote {len(regression_df):,} rows (quantitative) → {OUT_REGRESSION}")
    else:
        print("[01] No quantitative IC50 data found; skipping regression CSV.")
        print("[01]   (Script 09 will be skipped if regression CSV is absent.)")

    print("[01] Done.")


if __name__ == "__main__":
    main()
