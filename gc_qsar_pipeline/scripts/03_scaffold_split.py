"""
Scaffold-aware 70/15/15 train/val/test split of data/gra_standardised.csv.
Non-steroidal: Bemis-Murcko scaffold split. Steroidal: substituent-fingerprint
KMeans clustering (clusters on C16/C17 side chains, not the shared steroid core).
Outputs: data/split_{train,val,test}.csv
"""

import random
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import KMeans

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
IN_CSV = DATA_DIR / "gra_standardised.csv"
OUT_TRAIN = DATA_DIR / "split_train.csv"
OUT_VAL   = DATA_DIR / "split_val.csv"
OUT_TEST  = DATA_DIR / "split_test.csv"

TRAIN_FRAC   = 0.70
VAL_FRAC     = 0.15
RANDOM_STATE = 42
KMEANS_K     = 10
ECFP2_NBITS  = 1024


def is_steroid(mol):
    """Detect the 6-6-6-5 fused ring system (steroid core) by ring membership."""
    if mol is None:
        return False
    atom_rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    six  = [r for r in atom_rings if len(r) == 6]
    five = [r for r in atom_rings if len(r) == 5]
    if len(six) < 3 or not five:
        return False
    for i in range(len(six) - 2):
        for j in range(i + 1, len(six) - 1):
            if len(six[i] & six[j]) < 2:
                continue
            for k in range(j + 1, len(six)):
                if len(six[j] & six[k]) < 2:
                    continue
                if any(len(six[r] & f) >= 2 for r in (i, j, k) for f in five):
                    return True
    return False


def murcko_scaffold(mol):
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaf, canonical=True) if scaf else None
    except Exception:
        return None


def scaffold_split_nonsteroidal(df, rng):
    """Greedy Bemis-Murcko scaffold split. Returns (train, val, test, train_scaffold_set)."""
    print(f"[03]   Extracting Murcko scaffolds for {len(df):,} non-steroidal compounds …")

    scaffold_to_idx = defaultdict(list)
    acyclic_idx = []

    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        scaf = murcko_scaffold(mol) if mol is not None else None
        if scaf:
            scaffold_to_idx[scaf].append(idx)
        else:
            acyclic_idx.append(idx)

    if acyclic_idx:
        print(f"[03]   {len(acyclic_idx)} acyclic compounds → training.")

    sorted_scaffolds = sorted(scaffold_to_idx, key=lambda s: len(scaffold_to_idx[s]), reverse=True)

    n_total = len(df)
    train_target = int(n_total * TRAIN_FRAC)
    val_target   = int(n_total * VAL_FRAC)

    train_idx = list(acyclic_idx)
    train_scaffolds = set()
    remaining = []

    for scaf in sorted_scaffolds:
        if len(train_idx) < train_target:
            train_idx.extend(scaffold_to_idx[scaf])
            train_scaffolds.add(scaf)
        else:
            remaining.append(scaf)

    rng.shuffle(remaining)
    val_idx, test_idx = [], []
    for scaf in remaining:
        if len(val_idx) < val_target:
            val_idx.extend(scaffold_to_idx[scaf])
        else:
            test_idx.extend(scaffold_to_idx[scaf])

    for name, idx_list, target in [
        ("train", train_idx, TRAIN_FRAC),
        ("val",   val_idx,   VAL_FRAC),
        ("test",  test_idx,  1.0 - TRAIN_FRAC - VAL_FRAC),
    ]:
        actual = len(idx_list) / max(n_total, 1)
        if abs(actual - target) > 0.05:
            warnings.warn(
                f"[03] {name}: target {target:.0%}, achieved {actual:.1%} "
                f"(large scaffolds cause overshoot)"
            )

    return (
        df.loc[train_idx].copy(),
        df.loc[val_idx].copy(),
        df.loc[test_idx].copy(),
        train_scaffolds,
    )


def _substituent_fingerprint(mol, nbits):
    """Morgan fingerprint over non-scaffold atoms only (captures side-chain variation)."""
    scaffold = murcko_scaffold(mol)
    sub_atoms = None
    if scaffold:
        scaffold_mol = Chem.MolFromSmiles(scaffold)
        if scaffold_mol is not None:
            match = mol.GetSubstructMatch(scaffold_mol)
            if match:
                scaffold_idxs = set(match)
                sub_atoms = [i for i in range(mol.GetNumAtoms()) if i not in scaffold_idxs]

    if sub_atoms:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=1, nBits=nbits, fromAtoms=sub_atoms)
    else:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=1, nBits=nbits)
    return fp.ToList()


def cluster_split_steroidal(df, rng):
    """Substituent-fingerprint KMeans split for steroids (clusters on C16/C17 side chains)."""
    print(f"[03]   Computing substituent fingerprints for {len(df):,} steroidal compounds …")

    fps, valid_idx = [], []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        if mol is None:
            continue
        fps.append(_substituent_fingerprint(mol, ECFP2_NBITS))
        valid_idx.append(idx)

    if not fps:
        warnings.warn("[03] No valid steroidal SMILES; steroidal split will be empty.")
        empty = pd.DataFrame(columns=df.columns)
        return empty, empty, empty

    X = np.array(fps, dtype=np.float32)
    df_valid = df.loc[valid_idx].copy()
    k = min(KMEANS_K, len(X))

    print(f"[03]   KMeans clustering (k={k}) …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cluster_labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X)

    train_idx, val_idx, test_idx = [], [], []
    for cluster_id in range(k):
        positions = np.where(cluster_labels == cluster_id)[0]
        indices = [valid_idx[p] for p in positions]
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            train_idx.extend(indices)
            continue
        n_train = round(n * TRAIN_FRAC)
        n_val   = round(n * VAL_FRAC)
        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train:n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])

    return (
        df_valid.loc[train_idx].copy(),
        df_valid.loc[val_idx].copy(),
        df_valid.loc[test_idx].copy(),
    )


def main():
    RDLogger.DisableLog("rdApp.*")

    print(f"[03] Loading {IN_CSV} …")
    df = pd.read_csv(IN_CSV)
    df = df[df["canonical_smiles"].notna()].reset_index(drop=True)
    print(f"[03] {len(df):,} compounds")

    if len(df) == 0:
        raise ValueError("[03] No compounds found. Run 02_standardise_structures.py first.")

    print("[03] Classifying steroidal / non-steroidal …")
    is_ster = [is_steroid(Chem.MolFromSmiles(s)) for s in df["canonical_smiles"]]
    nonsteroidal_df = df[~pd.Series(is_ster)].copy()
    steroidal_df    = df[ pd.Series(is_ster)].copy()
    print(f"[03]   Non-steroidal: {len(nonsteroidal_df):,}   Steroidal: {len(steroidal_df):,}")

    rng = random.Random(RANDOM_STATE)
    all_trains, all_vals, all_tests = [], [], []
    train_scaffolds_ns = set()

    if len(nonsteroidal_df) > 0:
        print("[03] Strategy 1: Bemis-Murcko scaffold split (non-steroidal) …")
        tr, va, te, train_scaffolds_ns = scaffold_split_nonsteroidal(nonsteroidal_df, rng)
        all_trains.append(tr); all_vals.append(va); all_tests.append(te)
        print(f"[03]   → train={len(tr):,}  val={len(va):,}  test={len(te):,}")

    if len(steroidal_df) > 0:
        print("[03] Strategy 2: substituent-stratified KMeans split (steroidal) …")
        tr, va, te = cluster_split_steroidal(steroidal_df, rng)
        all_trains.append(tr); all_vals.append(va); all_tests.append(te)
        print(f"[03]   → train={len(tr):,}  val={len(va):,}  test={len(te):,}")

    train_df = pd.concat(all_trains, ignore_index=True)
    val_df   = pd.concat(all_vals,   ignore_index=True)
    test_df  = pd.concat(all_tests,  ignore_index=True)

    train_df["split"] = "train"
    val_df["split"]   = "val"
    test_df["split"]  = "test"

    total = len(train_df) + len(val_df) + len(test_df)
    print("\n[03] ── Split summary ────────────────────────────────")
    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n = len(split)
        n_active = (split["label"] == 1).sum()
        print(f"[03]   {name:<5}: {n:>5,} ({100*n/total:.1f}%)  "
              f"active={n_active:,}  inactive={n - n_active:,}")

    if train_scaffolds_ns:
        test_scaffolds_ns = set()
        for s in test_df["canonical_smiles"]:
            mol = Chem.MolFromSmiles(str(s))
            if mol and not is_steroid(mol):
                scaf = murcko_scaffold(mol)
                if scaf:
                    test_scaffolds_ns.add(scaf)
        overlap = train_scaffolds_ns & test_scaffolds_ns
        print(f"\n[03]   Non-steroidal scaffold overlap (train ∩ test): {len(overlap)}")
        if not overlap:
            print("[03]   ✓ Zero scaffold overlap confirmed.")
        else:
            print(f"[03]   WARNING: {len(overlap)} overlapping scaffolds!")
    print()

    train_df.to_csv(OUT_TRAIN, index=False)
    val_df.to_csv(OUT_VAL,     index=False)
    test_df.to_csv(OUT_TEST,   index=False)
    print(f"[03] Wrote → {OUT_TRAIN}\n[03] Wrote → {OUT_VAL}\n[03] Wrote → {OUT_TEST}")
    print("[03] Done.")


if __name__ == "__main__":
    main()
