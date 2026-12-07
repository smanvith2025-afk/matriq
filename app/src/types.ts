export interface CreepCurveData {
  calibration_disclaimer: string;
  inputs: {
    target_life_h: number;
    temperature_C: number;
    stress_MPa: number;
  };
  summary: {
    simulated_rupture_time_h: number;
    relative_calibration_error: number;
    final_strain_pct: number;
    t_secondary_start_h: number;
    t_tertiary_start_h: number;
  };
  time_h: number[];
  strain_total: number[];
  strain_primary: number[];
  strain_creep_sec_tert: number[];
  strain_rate_per_h: number[];
  damage_omega: number[];
}

export interface BladeSection {
  section: number;
  z_norm: number;
  z_mm: number;
  radius_mm: number;
  area_ratio: number;
  stress_MPa: number;
  temperature_C: number;
  predicted_life_h: number;
  damage_at_failure: number;
  strain_at_failure_pct: number;
  is_critical: boolean;
}

export interface Blade1DData {
  honesty_label: string;
  calibration_disclaimer: string;
  operating_conditions: {
    rpm: number;
    r_hub_m: number;
    span_m: number;
    taper_tip_ratio: number;
    density_kg_m3: number;
    t_root_C: number;
    t_peak_C: number;
    t_tip_C: number;
    peak_span_frac: number;
  };
  summary: {
    root_stress_MPa: number;
    critical_section_idx: number;
    critical_z_norm: number;
    critical_z_mm: number;
    critical_stress_MPa: number;
    critical_temperature_C: number;
    emergent_blade_life_h: number;
    illustrative_tip_elongation_mm_at_failure: number;
  };
  time_h: number[];
  illustrative_elongation_mm: number[];
  sections: BladeSection[];
}

export interface ShapComparisonItem {
  feature: string;
  value: number;
  units: string;
  tier: string;
  expected_direction: number;
  shap_before: number;
  shap_after: number;
  cp_viol_frac_before: number | null;
  cp_viol_frac_after: number | null;
}

export interface AlloyCasePayload {
  mode: string;
  id: string;
  row_idx: number | null;
  alloy_id: number | null;
  alloy_name: string;
  generation: string;
  source_citation: string;
  selection_rule: {
    code: string;
    badge: string;
    description: string;
  };
  conditions: {
    temperature_C: number;
    stress_MPa: number;
    composition: Record<string, number>;
  };
  predictions: {
    lab_truth_h: number | null;
    lab_truth_log10: number | null;
    first_model_h: number;
    first_model_log10: number;
    matriq_fixed_h: number;
    matriq_fixed_log10: number;
    abs_err_before_log10: number | null;
    abs_err_after_log10: number | null;
  };
  per_prediction_trust: {
    conformal_80: {
      half_width_log10: number;
      factor_half_width: number;
      low_h: number;
      high_h: number;
      low_log10: number;
      high_log10: number;
      covers_truth: boolean | null;
      empirical_coverage: number;
    };
    conformal_90: {
      half_width_log10: number;
      factor_half_width: number;
      low_h: number;
      high_h: number;
      low_log10: number;
      high_log10: number;
      covers_truth: boolean | null;
      empirical_coverage: number;
    };
    ood: {
      knn3_distance: number;
      threshold_p95: number;
      is_ood: boolean;
      in_domain_rmse: number;
      ood_rmse: number;
      in_domain_r2: number;
      ood_r2: number;
    };
  };
  shap_comparison: ShapComparisonItem[];
  creep_curves: {
    lab_truth: CreepCurveData | null;
    first_model: CreepCurveData;
    matriq_fixed: CreepCurveData;
  };
  blade_1d: Blade1DData;
  test_protocol: {
    data: {
      generated_utc: string;
      standard_references: string[];
      lab_verification_warning: string;
      alloy: {
        name: string;
        composition_wt: Record<string, number>;
        ood_status: {
          is_ood: boolean;
          knn3_distance: number;
          threshold_p95: number;
        };
      };
      design_basis: {
        repeat_scatter_sd_log10: number;
        conformal_90pct_factor: number;
      };
      test_matrix: Array<{
        condition_id: string;
        temperature_C: number;
        stress_MPa: number;
        predicted_life_h: number | null;
        conformal_90pct_window_h: [number, number] | null;
        recommended_replicates: number;
        rationale: string;
      }>;
      model_blind_spots: string[];
    };
    markdown: string;
  };
}

export interface MetricStats {
  mean: number;
  std: number;
  ci95: [number, number];
}

export interface ModelMetricBlock {
  r2: MetricStats;
  rmse: MetricStats;
  mae: MetricStats;
  within_2x: MetricStats;
  within_3x: MetricStats;
}

export interface PhysicsAuditMetric {
  median: number;
  mean: number;
  q25: number;
  q75: number;
  pct_within_cited_range: number;
  pct_non_positive_or_flat: number;
  outside_cited_range_flag: boolean;
}

export interface PhysicsAuditModel {
  n_stress_exponent: PhysicsAuditMetric;
  q_app_kj_mol: PhysicsAuditMetric;
}

export interface ErrorBudgetItem {
  rank: number;
  source: string;
  kind: string;
  sigma_log10_life: number;
  factor_1sigma: number;
  assumption: string;
  physics_proxy_sigma_log10: number | null;
}

export interface RuleCatalogItem {
  feature: string;
  direction: number;
  tier: string;
  units: string;
  valid_range: [number, number];
  shap_threshold: number;
  mechanism: string;
  caveat: string;
  reference: {
    authors: string;
    year: number;
    title: string;
    venue: string;
    pages: string;
    doi: string;
    evidence_note: string;
  };
}

export interface TwinBundle {
  generated_utc: string;
  schema_version: string;
  disclaimers: {
    non_fea: string;
    calibration_circularity: string;
    evidence_separation: string;
  };
  selection_policy: string;
  feature_ranges: Record<
    string,
    { min: number; p05: number; median: number; p95: number; max: number }
  >;
  rules_catalog: RuleCatalogItem[];
  demo_alloys: AlloyCasePayload[];
  trust_report: {
    data_and_leakage: {
      rows: number;
      distinct_alloys: number;
      random_split_leakage_5x10: number;
      rows_per_generation: Record<string, number>;
      alloys_per_generation: Record<string, number>;
      scatter_floor_all_core_ties_rmse: number;
    };
    fair_testing_summary: {
      random_cv_r2_xgb: number;
      random_cv_rmse_xgb: number;
      alloy_grouped_r2_xgb: number;
      alloy_grouped_rmse_xgb: number;
      delta_r2_grouped_minus_random: number;
      generation_logo_headline: {
        finding: string;
        folds: Array<{
          name: string;
          n_test: number;
          n_distinct_alloys: number;
          r2: number;
          r2_ci95: [number, number];
          rmse: number;
          rmse_ci95: [number, number];
          within_2x: number;
        }>;
      };
    };
    audit_summary: {
      before_rules_passed: number;
      after_all_rules_passed: number;
      rules_total: number;
      failed_features_before: string[];
      rules_audited: Array<{
        feature: string;
        direction: number;
        tier: string;
        before: {
          shap_consistency_all: number;
          shap_consistency_active_gt0: number;
          shap_pass: boolean;
          cp_wrong_step_rate: number;
        };
        after_all_rules: {
          shap_consistency_all: number;
          shap_consistency_active_gt0: number;
          shap_pass: boolean;
          cp_wrong_step_rate: number;
        };
      }>;
    };
    monotone_fix_summary: {
      honest_framing: string;
      xgb_fixed_all_rules: {
        r2_before: number;
        r2_after: number;
        r2_diff: number;
        r2_p_value: number;
        rmse_before: number;
        rmse_after: number;
        rmse_diff: number;
        rmse_p_value: number;
        within_2x_after: number;
        per_alloy_closer: number;
        per_alloy_worse: number;
        per_alloy_tied: number;
      };
    };
  };
  cv_leaderboard: {
    alloy_grouped_cv: Record<string, ModelMetricBlock>;
    random_cv: Record<string, ModelMetricBlock>;
    source_grouped_cv: Record<string, ModelMetricBlock>;
    random_vs_grouped_drop: Record<string, { delta_r2_grouped_minus_random: number; delta_rmse_grouped_minus_random: number }>;
  };
  physics_audit: {
    literature_ranges: {
      n_stress_exponent: { range: [number, number] };
      q_app_kj_mol: { range: [number, number] };
    };
    models: Record<string, PhysicsAuditModel>;
  };
  error_budget: {
    n_mc: number;
    seed: number;
    ranked_budget: ErrorBudgetItem[];
  };
  uncertainty_ood: {
    conformal: Record<
      string,
      Record<
        "nominal_80pct" | "nominal_90pct",
        {
          empirical_coverage: number;
          mean_width_log10: number;
          mean_half_width_log10: number;
          mean_factor_half_width: number;
          per_generation: Record<
            string,
            { n_evals: number; coverage: number; mean_width_log10: number }
          >;
        }
      >
    >;
    ood_detection_knn3_p95: {
      n_evals: number;
      ood_flagged_evals: number;
      ood_flagged_rate: number;
      ood_rate_by_generation: Record<string, number>;
      in_domain_metrics_fixed_xgb: { r2: number; rmse: number; mae: number; within_2x: number };
      ood_metrics_fixed_xgb: { r2: number; rmse: number; mae: number; within_2x: number };
    };
  };
  flag_validation: {
    evaluations: {
      large_error_gt_2x: Record<
        string,
        { precision: number; recall: number; false_alarm_rate_fpr: number; lift_over_base_rate: number; base_error_rate: number }
      >;
    };
  };
}
