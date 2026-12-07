"""Run all Phase 1 Core Science pipelines end-to-end."""
from __future__ import annotations

from matriq.audit.flag_validation import run_flag_validation
from matriq.audit.shap_audit import run_before_audit
from matriq.fix.monotone import run_monotone_fix
from matriq.models.evaluate import run_phase1_cv
from matriq.uncertainty.conformal import run_uncertainty_and_ood


def main() -> None:
    run_phase1_cv()
    run_before_audit()
    run_monotone_fix()
    run_flag_validation()
    run_uncertainty_and_ood()


if __name__ == "__main__":
    main()
