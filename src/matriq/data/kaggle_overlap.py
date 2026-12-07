"""Measure overlap between an unverified external CSV (e.g., Kaggle) and MATRIQ's merged dataset.

Never used for headline results; outputs comparison metrics for DATA_CARD.md only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from matriq.data.merge_creep_datasets import (
    ATOMIC_MASS,
    assign_alloy_ids,
    find_matches,
    leakage_score,
    load_table,
    standardise,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle-csv", required=True)
    ap.add_argument("--kaggle-map", required=True)
    ap.add_argument("--merged", default="data/processed/merged_creep.csv")
    ap.add_argument("--out", default="results/phase0/kaggle_overlap.json")
    a = ap.parse_args()

    merged = pd.read_csv(a.merged)
    with open(a.kaggle_map, encoding="utf-8") as f:
        k_cfg = json.load(f)
    k_df, k_elems = standardise(load_table(a.kaggle_csv), k_cfg, "kaggle_unverified")

    elems = sorted({c for c in merged.columns if c in ATOMIC_MASS} | set(k_elems))
    for el in elems:
        if el not in merged.columns:
            merged[el] = 0.0
        if el not in k_df.columns:
            k_df[el] = 0.0

    k_df = assign_alloy_ids(k_df, elems)
    matches = find_matches(merged, k_df, elems)
    dup_rows = int(matches[matches["verdict"] == "duplicate"]["extra_index"].nunique()) if len(matches) else 0
    conf_rows = int(matches[matches["verdict"] == "conflict"]["extra_index"].nunique()) if len(matches) else 0

    out = {
        "kaggle_rows": int(len(k_df)),
        "kaggle_distinct_alloys": int(k_df["alloy_id"].nunique()),
        "kaggle_random_leakage_5x10": float(leakage_score(k_df)),
        "matched_duplicate_rows_in_merged": dup_rows,
        "matched_conflict_rows_in_merged": conf_rows,
        "overlap_fraction": float((dup_rows + conf_rows) / max(len(k_df), 1)),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
