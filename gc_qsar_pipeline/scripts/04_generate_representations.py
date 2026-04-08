"""
04_generate_representations.py
Generates ECFP4 fingerprints, RDKit physicochemical descriptors, and molecular
graphs for each data split and saves them to data/.
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

SPLITS = ["train", "val", "test"]
SPLIT_CSVS = {s: DATA_DIR / f"split_{s}.csv" for s in SPLITS}

ECFP4_RADIUS = 2
ECFP4_NBITS = 1024

HYBRIDISATION_MAP = {
    Chem.rdchem.HybridizationType.SP:    1,
    Chem.rdchem.HybridizationType.SP2:   2,
    Chem.rdchem.HybridizationType.SP3:   3,
    Chem.rdchem.HybridizationType.SP3D:  4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
    Chem.rdchem.HybridizationType.OTHER: 0,
    Chem.rdchem.HybridizationType.UNSPECIFIED: 0,
}

BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE:   1,
    Chem.rdchem.BondType.DOUBLE:   2,
    Chem.rdchem.BondType.TRIPLE:   3,
    Chem.rdchem.BondType.AROMATIC: 4,
}


def mol_to_ecfp4(mol):
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=ECFP4_RADIUS, nBits=ECFP4_NBITS)
        return np.array(fp.ToList(), dtype=np.uint8)
    except Exception as exc:
        warnings.warn(f"ECFP4 failed: {exc}")
        return None


def mol_to_rdkit_desc(mol, desc_funcs):
    """Compute all RDKit descriptors; NaN where a function raises or returns None."""
    values = np.full(len(desc_funcs), np.nan, dtype=np.float64)
    for i, (_, func) in enumerate(desc_funcs):
        try:
            v = func(mol)
            if v is not None:
                values[i] = v
        except Exception:
            pass  # stays NaN
    return np.where(np.isinf(values), np.nan, values)


def mol_to_graph(mol, smiles):
    """Build a graph dict with node and edge features; returns None on failure.

    edge_index and edge_features cover both directions for each bond so GNN
    message passing can go both ways without a separate transpose step.
    """
    try:
        node_features = np.array(
            [
                [
                    a.GetAtomicNum(),
                    HYBRIDISATION_MAP.get(a.GetHybridization(), 0),
                    int(a.GetIsAromatic()),
                    a.GetFormalCharge(),
                    a.GetTotalNumHs(),
                ]
                for a in mol.GetAtoms()
            ],
            dtype=np.float32,
        )

        src, dst, ef = [], [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bt = BOND_TYPE_MAP.get(bond.GetBondType(), 0)
            ir = int(bond.IsInRing())
            src += [i, j]
            dst += [j, i]
            ef += [[bt, ir], [bt, ir]]

        # np.array on an empty list gives shape (0,); explicitly reshape to (0, 2)
        # so that edge_features always has a consistent second dimension.
        edge_index = (
            np.array([src, dst], dtype=np.int64) if src
            else np.zeros((2, 0), dtype=np.int64)
        )
        edge_features = np.array(ef, dtype=np.float32).reshape(-1, 2)

        return {
            "smiles": smiles,
            "node_features": node_features,
            "edge_index": edge_index,
            "edge_features": edge_features,
        }
    except Exception as exc:
        warnings.warn(f"Graph failed for '{smiles[:40]}': {exc}")
        return None


def main():

    RDLogger.DisableLog("rdApp.*")

    missing = [p for p in SPLIT_CSVS.values() if not p.exists()]
    if missing:
        print(f"[04] ERROR: missing input files: {[str(p) for p in missing]}")
        print("[04] Run 03_scaffold_split.py first.")
        sys.exit(1)

    # Build descriptor function list once — avoids repeated construction
    # inside per-molecule calls, and lets us use the same list for all splits.
    desc_funcs = list(Descriptors.descList)  # [(name, func), ...]
    descriptor_names = [name for name, _ in desc_funcs]
    print(f"[04] RDKit descriptors: {len(descriptor_names)}")

    (DATA_DIR / "descriptor_names.txt").write_text("\n".join(descriptor_names))
    print(f"[04] Wrote descriptor_names.txt")

    for split in SPLITS:
        print(f"\n[04] ── {split} ─────────────────────────────────────")
        df = pd.read_csv(SPLIT_CSVS[split])
        df = df[df["canonical_smiles"].notna()].reset_index(drop=True)
        n = len(df)
        print(f"[04]   {n:,} compounds")

        if n == 0:
            print(f"[04]   WARNING: empty split — skipping.")
            continue

        mols = []
        n_parse_fail = 0
        for smi in df["canonical_smiles"]:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                n_parse_fail += 1
            mols.append(mol)
        if n_parse_fail:
            print(f"[04]   WARNING: {n_parse_fail} SMILES failed to parse.")

        smiles_list = df["canonical_smiles"].tolist()

        print(f"[04]   Generating ECFP4 …")
        ecfp4_rows = []
        n_ecfp4_fail = 0
        for mol, smi in zip(mols, smiles_list):
            if mol is None:
                ecfp4_rows.append(np.zeros(ECFP4_NBITS, dtype=np.uint8))
                n_ecfp4_fail += 1
            else:
                fp = mol_to_ecfp4(mol)
                if fp is None:
                    # Zero vectors have Tanimoto similarity of zero with all training
                    # compounds — flag these for review before interpreting SVM results.
                    ecfp4_rows.append(np.zeros(ECFP4_NBITS, dtype=np.uint8))
                    n_ecfp4_fail += 1
                else:
                    ecfp4_rows.append(fp)
        if n_ecfp4_fail:
            print(f"[04]   WARNING: {n_ecfp4_fail} ECFP4 failures replaced with zero vectors.")
            print(f"[04]   Zero vectors have zero Tanimoto similarity with all training "
                  f"compounds — review these compounds before interpreting SVM results.")
        ecfp4 = np.stack(ecfp4_rows)
        np.save(DATA_DIR / f"ecfp4_{split}.npy", ecfp4)
        print(f"[04]   Saved ECFP4 {ecfp4.shape} → ecfp4_{split}.npy")

        print(f"[04]   Generating RDKit descriptors ({len(descriptor_names)}) …")
        desc_rows = []
        for mol, smi in zip(mols, smiles_list):
            if mol is None:
                desc_rows.append(np.full(len(desc_funcs), np.nan))
            else:
                try:
                    desc_rows.append(mol_to_rdkit_desc(mol, desc_funcs))
                except Exception as exc:
                    warnings.warn(f"Descriptor failed for '{smi[:40]}': {exc}")
                    desc_rows.append(np.full(len(desc_funcs), np.nan))
        rdkit_desc = np.stack(desc_rows)
        nan_frac = np.isnan(rdkit_desc).mean()
        print(f"[04]   NaN fraction: {nan_frac:.3f}")
        np.save(DATA_DIR / f"rdkit_desc_{split}.npy", rdkit_desc)
        print(f"[04]   Saved descriptors {rdkit_desc.shape} → rdkit_desc_{split}.npy")

        print(f"[04]   Generating molecular graphs …")
        graphs = []
        n_graph_fail = 0
        for mol, smi in zip(mols, smiles_list):
            if mol is None:
                graphs.append(None)
                n_graph_fail += 1
            else:
                g = mol_to_graph(mol, smi)
                if g is None:
                    n_graph_fail += 1
                graphs.append(g)
        if n_graph_fail:
            print(f"[04]   WARNING: {n_graph_fail} graph failures (stored as None).")
        graphs_path = DATA_DIR / f"graphs_{split}.pkl"
        with open(graphs_path, "wb") as fh:
            pickle.dump(graphs, fh, protocol=4)
        n_valid = sum(1 for g in graphs if g is not None)
        print(f"[04]   Saved {n_valid}/{n} graphs → graphs_{split}.pkl")

    print("\n[04] Done.")
    # Year 2 scope — not implemented in this repository
    # Load graphs_{split}.pkl into torch_geometric.data.Data objects for GNN training.


if __name__ == "__main__":
    main()
