"""
Standardise SMILES from data/gra_binary.csv: salt removal, tautomer normalisation,
charge neutralisation, drug-likeness filter (MW, logP, macrocycles, peptides).
Output: data/gra_standardised.csv (passed compounds only)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
IN_CSV = DATA_DIR / "gra_binary.csv"
OUT_CSV = DATA_DIR / "gra_standardised.csv"

MW_MAX = 800.0
LOGP_MAX = 7.0
MAX_TAUTOMERS = 10
MACROCYCLE_RING_SIZE = 8
MIN_AMIDE_BONDS = 3

_AMIDE_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")


def _make_standardisers():
    remover = rdMolStandardize.LargestFragmentChooser()
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(MAX_TAUTOMERS)
    uncharger = rdMolStandardize.Uncharger()
    return remover, enumerator, uncharger


def standardise_one(smiles, remover, enumerator, uncharger):
    """Run one SMILES through the full standardisation pipeline.

    Returns a dict with canonical_smiles (None if rejected), mw, logp,
    and standardisation_status.
    """
    status = "passed"

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return {"canonical_smiles": None, "mw": np.nan, "logp": np.nan,
                "standardisation_status": "parse_failed"}

    try:
        before = Chem.MolToSmiles(mol)
        mol = remover.choose(mol)
        if Chem.MolToSmiles(mol) != before:
            status = "salt_removed"
    except Exception as exc:
        warnings.warn(f"Salt removal failed for '{smiles[:40]}': {exc}")
        return {"canonical_smiles": None, "mw": np.nan, "logp": np.nan,
                "standardisation_status": "desalt_failed"}

    try:
        before = Chem.MolToSmiles(mol)
        mol = enumerator.Canonicalize(mol)
        if Chem.MolToSmiles(mol) != before:
            status = "tautomer_normalised"
    except Exception as exc:
        warnings.warn(f"Tautomer normalisation failed for '{smiles[:40]}': {exc}")
        status = "tautomer_failed"

    try:
        before = Chem.MolToSmiles(mol)
        mol = uncharger.uncharge(mol)
        if Chem.MolToSmiles(mol) != before:
            status = "charge_neutralised"
    except Exception as exc:
        warnings.warn(f"Charge neutralisation failed for '{smiles[:40]}': {exc}")

    try:
        mw = rdMolDescriptors.CalcExactMolWt(mol)
        logp = Descriptors.MolLogP(mol)
    except Exception:
        return {"canonical_smiles": None, "mw": np.nan, "logp": np.nan,
                "standardisation_status": "property_failed"}

    if mw > MW_MAX:
        return {"canonical_smiles": None, "mw": mw, "logp": logp,
                "standardisation_status": "removed_mw"}
    if logp > LOGP_MAX:
        return {"canonical_smiles": None, "mw": mw, "logp": logp,
                "standardisation_status": "removed_logp"}

    # Steroids have only 5- and 6-membered rings so this filter doesn't affect them
    if any(len(r) >= MACROCYCLE_RING_SIZE for r in mol.GetRingInfo().AtomRings()):
        return {"canonical_smiles": None, "mw": mw, "logp": logp,
                "standardisation_status": "removed_macrocycle"}

    if len(mol.GetSubstructMatches(_AMIDE_SMARTS)) >= MIN_AMIDE_BONDS:
        return {"canonical_smiles": None, "mw": mw, "logp": logp,
                "standardisation_status": "removed_peptide"}

    try:
        canonical = Chem.MolToSmiles(mol, canonical=True)
    except Exception as exc:
        warnings.warn(f"Canonical SMILES failed for '{smiles[:40]}': {exc}")
        return {"canonical_smiles": None, "mw": mw, "logp": logp,
                "standardisation_status": "canonical_failed"}

    return {"canonical_smiles": canonical, "mw": mw, "logp": logp,
            "standardisation_status": status}


def main():
    RDLogger.DisableLog("rdApp.*")

    print(f"[02] Loading {IN_CSV} …")
    df = pd.read_csv(IN_CSV)
    print(f"[02] Input: {len(df):,} compounds")

    remover, enumerator, uncharger = _make_standardisers()

    results = []
    for i, (_, row) in enumerate(df.iterrows()):
        std = standardise_one(row["smiles"], remover, enumerator, uncharger)
        results.append({
            "original_smiles": row["smiles"],
            "canonical_smiles": std["canonical_smiles"],
            "label": row["label"],
            "mw": std["mw"],
            "logp": std["logp"],
            "standardisation_status": std["standardisation_status"],
        })
        if (i + 1) % 500 == 0:
            print(f"[02]   Processed {i+1:,}/{len(df):,} …")

    all_df = pd.DataFrame(results)

    print("\n[02] ── Standardisation summary ──────────────────────")
    print(f"[02]   Input: {len(df):,}")
    for label, count in all_df["standardisation_status"].value_counts().items():
        print(f"[02]   {label:<26}: {count:>6,}")
    print("[02] ──────────────────────────────────────────────────\n")

    passed_df = all_df[all_df["canonical_smiles"].notna()].copy()
    passed_df.to_csv(OUT_CSV, index=False)
    print(f"[02] Wrote {len(passed_df):,} passed compounds → {OUT_CSV}")
    print(f"[02] Removed {len(df) - len(passed_df):,} compounds total")
    print("[02] Done.")


if __name__ == "__main__":
    main()
