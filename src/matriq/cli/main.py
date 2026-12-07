"""MATRIQ CLI entrypoint: `matriq splits-report`, `matriq audit`, and `matriq fix`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from matriq.audit.rule_pack import load_rule_pack
from matriq.cli.trust_report import (
    build_trust_report_from_precomputed,
    build_trust_report_live,
    render_trust_report_html,
)
from matriq.data.audit_raw import classify_generation
from matriq.data.merge_creep_datasets import ATOMIC_MASS, assign_alloy_ids, leakage_score
from matriq.splits.cv import build_source_supergroups, get_alloy_grouped_splits


def _cmd_splits_report(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.data)
    if args.group_col not in df.columns:
        elems = [c for c in df.columns if c in ATOMIC_MASS]
        df = assign_alloy_ids(df, elems)
        group_col = "alloy_id"
    else:
        group_col = args.group_col
        df["alloy_id"] = df[group_col]

    leak = leakage_score(df, folds=args.folds, repeats=args.repeats, seed=args.seed)
    splits = get_alloy_grouped_splits(df, n_splits=args.folds, n_repeats=args.repeats, seed=args.seed)
    alloys = df["alloy_id"].to_numpy()
    zero_overlap = all(set(alloys[s["train_idx"]]).isdisjoint(set(alloys[s["test_idx"]])) for s in splits)

    counts = df["alloy_id"].value_counts()
    report = {
        "dataset_path": str(args.data),
        "rows": int(len(df)),
        "distinct_groups": int(df["alloy_id"].nunique()),
        "group_col": group_col,
        "folds": int(args.folds),
        "repeats": int(args.repeats),
        "seed": int(args.seed),
        "random_split_leakage": float(leak),
        "grouped_splits_verified_zero_overlap": bool(zero_overlap),
        "rows_per_group": {
            "min": int(counts.min()),
            "median": float(counts.median()),
            "mean": float(counts.mean()),
            "max": int(counts.max()),
        },
    }
    if "Re" in df.columns:
        gens = classify_generation(df)
        report["rows_per_generation"] = {str(k): int(v) for k, v in gens.value_counts().items()}
        report["alloys_per_generation"] = {str(k): int(v) for k, v in df.groupby(gens)["alloy_id"].nunique().items()}
    if "source_citation" in df.columns:
        _, src_info = build_source_supergroups(df)
        report["source_supergroups"] = src_info

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== MATRIQ SPLITS REPORT ===")
    print(f"Dataset              : {args.data}")
    print(f"Rows / Distinct Alloys: {report['rows']} / {report['distinct_groups']}")
    print(f"Random-split leakage : {report['random_split_leakage']:.1%} ({args.folds}-fold x {args.repeats})")
    print(f"Grouped zero-overlap : {report['grouped_splits_verified_zero_overlap']}")
    if args.out_json:
        print(f"Wrote {args.out_json}")
    return 0


def _cmd_audit_or_fix(args: argparse.Namespace, apply_fix: bool) -> int:
    pack = load_rule_pack(args.rules)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_precomputed:
        pre = Path(args.from_precomputed)
        phase0_dir = Path(args.phase0_dir) if args.phase0_dir else pre.parent / "phase0"
        report = build_trust_report_from_precomputed(phase0_dir, pre, pack, Path(args.data))
    else:
        df = pd.read_csv(args.data)
        report = build_trust_report_live(
            df=df,
            rule_pack=pack,
            dataset_path=args.data,
            group_col=args.group_col,
            folds=args.folds,
            repeats=args.repeats,
            seed=args.seed,
            apply_fix=apply_fix,
            fix_mode=getattr(args, "mode", "all_rules"),
        )

    json_path = out_dir / "trust_report.json"
    html_path = out_dir / "trust_report.html"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(render_trust_report_html(report), encoding="utf-8")

    au = report["audit_summary"]
    print(f"=== MATRIQ {'FIX' if apply_fix else 'AUDIT'} TRUST REPORT ===")
    print(f"Rule pack   : {pack.pack_id} ({au['rules_total']} rules)")
    print(f"Before pass : {au['before_rules_passed']}/{au['rules_total']}")
    if au.get("after_all_rules_passed") is not None:
        print(f"Fixed pass  : {au['after_all_rules_passed']}/{au['rules_total']}")
    print(f"Wrote {json_path} and {html_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="matriq", description="MATRIQ metallurgy-audited ML CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("splits-report", help="Compute leakage score and grouped-split diagnostics")
    sp.add_argument("--data", default="data/processed/headline_creep.csv")
    sp.add_argument("--group-col", default="alloy_id")
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--repeats", type=int, default=10)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out-json", default=None)

    for cmd_name, is_fix in [("audit", False), ("fix", True)]:
        p = sub.add_parser(cmd_name, help=f"Run metallurgy {'fix & trust report' if is_fix else 'audit & trust report'}")
        p.add_argument("--data", default="data/processed/headline_creep.csv")
        p.add_argument("--rules", default="rules/nickel_creep.yaml")
        p.add_argument("--group-col", default="alloy_id")
        p.add_argument("--folds", type=int, default=5)
        p.add_argument("--repeats", type=int, default=10)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--from-precomputed", default=None, help="Directory with Phase 1 JSON artifacts (e.g. results/phase1)")
        p.add_argument("--phase0-dir", default=None, help="Directory with Phase 0 JSON artifacts (defaults to sibling phase0/)")
        p.add_argument("--out-dir", default="results/phase2")
        if is_fix:
            p.add_argument("--mode", choices=["all_rules", "failed_only"], default="all_rules")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "splits-report":
        return _cmd_splits_report(args)
    if args.command == "audit":
        return _cmd_audit_or_fix(args, apply_fix=False)
    if args.command == "fix":
        return _cmd_audit_or_fix(args, apply_fix=True)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
