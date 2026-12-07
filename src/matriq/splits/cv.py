"""Cross-validation split generators for MATRIQ.

Provides:
  - Random 5-fold x 10-repeat splits (demonstrates alloy leakage)
  - Alloy-grouped 5-fold x 10-repeat splits (primary fair benchmark)
  - Generation-grouped Leave-One-Generation-Out splits (with small-N caution)
  - Source-grouped 5-fold x 10-repeat splits over connected (source, alloy_id) components
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import RepeatedKFold


def _balanced_group_folds(
    groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign whole groups to `n_splits` folds balancing row counts."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    # Map each group to its row indices
    group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}
    # Shuffle groups then sort slightly? Pure shuffled greedy balance keeps repeats diverse
    perm_groups = rng.permutation(unique_groups)
    # Sort descending in bins or use pure shuffled greedy to ensure fold diversity across repeats
    fold_bins: list[list[int]] = [[] for _ in range(n_splits)]
    fold_counts = np.zeros(n_splits, dtype=int)
    for g in perm_groups:
        target_fold = int(np.argmin(fold_counts))
        fold_bins[target_fold].extend(group_to_idx[g].tolist())
        fold_counts[target_fold] += len(group_to_idx[g])

    n = len(groups)
    splits = []
    for f in range(n_splits):
        test_idx = np.sort(np.asarray(fold_bins[f], dtype=int))
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        train_idx = np.where(mask)[0]
        splits.append((train_idx, test_idx))
    return splits


def get_random_splits(
    df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, seed: int = 42
) -> list[dict]:
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    out = []
    for k, (tr, te) in enumerate(rkf.split(df)):
        out.append({
            "repeat": k // n_splits,
            "fold": k % n_splits,
            "name": f"r{k // n_splits}_f{k % n_splits}",
            "train_idx": tr,
            "test_idx": te,
        })
    return out


def get_alloy_grouped_splits(
    df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, seed: int = 42
) -> list[dict]:
    alloys = df["alloy_id"].to_numpy()
    out = []
    for r in range(n_repeats):
        folds = _balanced_group_folds(alloys, n_splits=n_splits, seed=seed + r)
        for f, (tr, te) in enumerate(folds):
            assert set(alloys[tr]).isdisjoint(set(alloys[te])), "Alloy leakage detected in alloy_grouped split!"
            out.append({
                "repeat": r,
                "fold": f,
                "name": f"r{r}_f{f}",
                "train_idx": tr,
                "test_idx": te,
            })
    return out


def get_generation_grouped_splits(df: pd.DataFrame) -> list[dict]:
    gens = df["generation"].astype(str).to_numpy()
    alloys = df["alloy_id"].to_numpy()
    order = [
        "Gen 1 (Re = 0, Ru = 0)",
        "Gen 2 (0 < Re <= 4 wt%, Ru = 0)",
        "Gen 3 (Re > 4 wt%, Ru = 0)",
        "Gen 4+ (Ru > 0)",
    ]
    present = [g for g in order if g in set(gens)]
    out = []
    for f, g in enumerate(present):
        te = np.where(gens == g)[0]
        tr = np.where(gens != g)[0]
        assert set(alloys[tr]).isdisjoint(set(alloys[te])), f"Alloy leakage in generation {g}!"
        out.append({
            "repeat": 0,
            "fold": f,
            "name": g,
            "train_idx": tr,
            "test_idx": te,
        })
    return out


def build_source_supergroups(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Connect any alloy_id and source_citation sharing rows so neither leaks across folds."""
    n = len(df)
    alloys = df["alloy_id"].to_numpy()
    sources = df["source_citation"].fillna("unknown").astype(str).to_numpy()

    # Check if any alloy spans multiple citations
    alloy_src_counts = df.groupby("alloy_id")["source_citation"].nunique()
    multi_src_alloys = int((alloy_src_counts > 1).sum())

    adj = np.eye(n, dtype=int)
    for col_vals in (alloys, sources):
        _, inv = np.unique(col_vals, return_inverse=True)
        for g_id in range(inv.max() + 1):
            idx = np.where(inv == g_id)[0]
            if len(idx) > 1:
                adj[np.ix_(idx, idx)] = 1

    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    info = {
        "distinct_alloys": int(df["alloy_id"].nunique()),
        "distinct_sources": int(pd.Series(sources).nunique()),
        "alloys_spanning_multiple_sources": multi_src_alloys,
        "connected_supergroups": int(n_comp),
    }
    return labels, info


def get_source_grouped_splits(
    df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, seed: int = 42
) -> tuple[list[dict], dict]:
    supergroups, info = build_source_supergroups(df)
    alloys = df["alloy_id"].to_numpy()
    sources = df["source_citation"].fillna("unknown").astype(str).to_numpy()
    out = []
    for r in range(n_repeats):
        folds = _balanced_group_folds(supergroups, n_splits=n_splits, seed=seed + 100 + r)
        for f, (tr, te) in enumerate(folds):
            assert set(alloys[tr]).isdisjoint(set(alloys[te])), "Alloy leakage in source_grouped split!"
            assert set(sources[tr]).isdisjoint(set(sources[te])), "Source leakage in source_grouped split!"
            out.append({
                "repeat": r,
                "fold": f,
                "name": f"r{r}_f{f}",
                "train_idx": tr,
                "test_idx": te,
            })
    return out, info
