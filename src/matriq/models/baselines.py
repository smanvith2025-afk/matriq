"""Models and physics baselines for MATRIQ creep rupture life prediction (log10 hours)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

CORE_ELEMENTS_ACTIVE = [
    "Al", "B", "C", "Co", "Cr", "Hf", "Ir", "Mo", "Nb",
    "Ni", "Re", "Ru", "Si", "Ta", "Ti", "W", "Y", "Zr",
]
CORE_FEATURES = CORE_ELEMENTS_ACTIVE + ["temperature_C", "stress_MPa"]


class LarsonMillerRegressor(BaseEstimator, RegressorMixin):
    """Larson-Miller-style creep baseline: log10(t_r) = f(log10(stress)) / T_K - C."""

    def __init__(self, use_composition: bool = False, alpha: float = 1.0, feature_names: list[str] | None = None):
        self.use_composition = use_composition
        self.alpha = alpha
        self.feature_names = feature_names

    def _design(self, X: np.ndarray) -> np.ndarray:
        names = self.feature_names or CORE_FEATURES
        t_idx = names.index("temperature_C")
        s_idx = names.index("stress_MPa")
        T_K = np.clip(X[:, t_idx] + 273.15, 300.0, 2000.0)
        inv_T = 1000.0 / T_K  # scaled for numerical conditioning
        log_s = np.log10(np.clip(X[:, s_idx], 1.0, None))
        cols = [inv_T, inv_T * log_s, inv_T * (log_s ** 2)]
        if self.use_composition:
            for j, name in enumerate(names):
                if name not in ("temperature_C", "stress_MPa"):
                    cols.append(inv_T * X[:, j])
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y: np.ndarray):
        Phi = self._design(np.asarray(X, dtype=float))
        if self.use_composition:
            self.reg_ = Ridge(alpha=self.alpha).fit(Phi, y)
        else:
            self.reg_ = LinearRegression().fit(Phi, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Phi = self._design(np.asarray(X, dtype=float))
        return self.reg_.predict(Phi)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    w2 = float(np.mean(abs_err <= np.log10(2.0)))
    w3 = float(np.mean(abs_err <= np.log10(3.0)))
    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "within_2x": w2,
        "within_3x": w3,
    }


def _inner_splits(X_tr: np.ndarray, groups_tr: np.ndarray | None, n_splits: int = 3, seed: int = 42):
    if groups_tr is not None and len(np.unique(groups_tr)) >= n_splits:
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(X_tr, groups=groups_tr))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(X_tr))


def fit_xgb_with_params(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    params: dict,
    monotone_constraints: tuple[int, ...] | None = None,
    seed: int = 42,
) -> XGBRegressor:
    kw = dict(
        objective="reg:squarederror",
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        tree_method="exact",
        **params,
    )
    if monotone_constraints is not None:
        kw["monotone_constraints"] = monotone_constraints
    return XGBRegressor(**kw).fit(X_tr, y_tr)


def tune_and_fit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray | None,
    monotone_constraints: tuple[int, ...] | None = None,
    seed: int = 42,
) -> tuple[XGBRegressor, dict]:
    grid = [
        {"max_depth": d, "learning_rate": 0.05, "n_estimators": ne, "min_child_weight": 3}
        for d in (3, 4, 5)
        for ne in (150, 250)
    ]
    splits = _inner_splits(X_tr, groups_tr, n_splits=3, seed=seed)
    best_rmse = float("inf")
    best_params = grid[0]
    for params in grid:
        fold_errs = []
        for itr, iva in splits:
            m = fit_xgb_with_params(
                X_tr[itr], y_tr[itr], params, monotone_constraints=monotone_constraints, seed=seed
            )
            pred = m.predict(X_tr[iva])
            fold_errs.append(float(np.sqrt(np.mean((pred - y_tr[iva]) ** 2))))
        mean_rmse = float(np.mean(fold_errs))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = params

    best_model = fit_xgb_with_params(
        X_tr, y_tr, best_params, monotone_constraints=monotone_constraints, seed=seed
    )
    return best_model, best_params


def tune_and_fit_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray | None,
    seed: int = 42,
) -> tuple[RandomForestRegressor, dict]:
    grid = [
        {"max_depth": d, "min_samples_leaf": msl}
        for d in (8, None)
        for msl in (1, 3)
    ]
    splits = _inner_splits(X_tr, groups_tr, n_splits=3, seed=seed)
    best_rmse = float("inf")
    best_params = grid[0]
    for params in grid:
        fold_errs = []
        for itr, iva in splits:
            m = RandomForestRegressor(n_estimators=80, random_state=seed, n_jobs=1, **params)
            m.fit(X_tr[itr], y_tr[itr])
            pred = m.predict(X_tr[iva])
            fold_errs.append(float(np.sqrt(np.mean((pred - y_tr[iva]) ** 2))))
        mean_rmse = float(np.mean(fold_errs))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = params

    best_model = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1, **best_params)
    best_model.fit(X_tr, y_tr)
    return best_model, best_params


def fit_linear(X_tr: np.ndarray, y_tr: np.ndarray) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]).fit(X_tr, y_tr)


def tune_and_fit_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray | None,
    seed: int = 42,
) -> tuple[Pipeline, dict]:
    splits = _inner_splits(X_tr, groups_tr, n_splits=3, seed=seed)
    best_rmse = float("inf")
    best_alpha = 1.0
    for alpha in (0.1, 1.0, 10.0, 100.0):
        fold_errs = []
        for itr, iva in splits:
            m = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))]).fit(X_tr[itr], y_tr[itr])
            pred = m.predict(X_tr[iva])
            fold_errs.append(float(np.sqrt(np.mean((pred - y_tr[iva]) ** 2))))
        mean_rmse = float(np.mean(fold_errs))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_alpha = alpha
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))]).fit(X_tr, y_tr), {"alpha": best_alpha}


def fit_gp(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> Pipeline:
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(nu=1.5, length_scale=1.0) + WhiteKernel(noise_level=0.05)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gp", GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=1)),
    ]).fit(X_tr, y_tr)
