"""Regression models and revenue forecasting.

Three continuous targets are modelled from the same data contract as the churn model:

* ``MonthlyCharges`` - pricing model: the monthly bill expected for a service bundle.
* ``tenure``         - how long a customer with this profile tends to stay (months).
* ``TotalCharges``   - lifetime revenue to date.

Columns that would leak the answer are excluded per target (e.g. TotalCharges is
roughly tenure x MonthlyCharges, so it is never a feature for either of them).

Six regressors are compared with 5-fold cross-validation on the training split; the
best is chosen on CV R^2 (never on the test split), and the held-out test split is
used only for reporting. Prediction intervals use split-conformal residuals from the
out-of-fold predictions, and their coverage is checked on the test split.

Revenue forecasts combine a churn probability with a monthly bill. The Telco label
marks customers who left in the last month, so the churn probability is treated as
a *monthly* hazard: expected revenue in month m = bill x (1 - p) ** m. This is a
labelled estimate, not an observed outcome.

    python -m retentioniq.models.regression      # train / refresh all targets
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from retentioniq import config
from retentioniq.data.loader import file_fingerprint, load_training_data
from retentioniq.data.schema import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, FIELD_BY_NAME, NUMERIC_COLUMNS

ARTIFACT_VERSION = 2
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
INTERVAL_COVERAGE = 0.9


@dataclass(frozen=True)
class TargetSpec:
    name: str
    label: str
    unit: str  # "$" or "months"
    description: str
    exclude: tuple[str, ...]
    log_target: bool = False

    @property
    def features(self) -> list[str]:
        return [c for c in FEATURE_COLUMNS if c not in self.exclude]

    def fmt(self, v: float) -> str:
        return f"${v:,.2f}" if self.unit == "$" else f"{v:,.1f} months"


TARGETS: dict[str, TargetSpec] = {
    "MonthlyCharges": TargetSpec(
        "MonthlyCharges", "Monthly bill", "$",
        "Pricing model - the monthly bill expected for this service bundle. Large gaps between "
        "the actual and predicted bill flag possible over- or under-pricing.",
        exclude=("MonthlyCharges", "TotalCharges")),
    "tenure": TargetSpec(
        "tenure", "Customer tenure", "months",
        "How long customers with this profile have stayed. Contract type and payment method "
        "dominate; it is an association, not a guarantee of future tenure.",
        exclude=("tenure", "TotalCharges")),
    "TotalCharges": TargetSpec(
        "TotalCharges", "Lifetime revenue to date", "$",
        "Revenue collected so far, predicted without tenure (which would make it trivial). "
        "Modelled on a log scale because lifetime revenue is heavily right-skewed.",
        exclude=("TotalCharges", "tenure"), log_target=True),
}

MODEL_LABELS = {
    "linear": "Linear regression",
    "ridge": "Ridge (L2)",
    "lasso": "Lasso (L1)",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "xgboost": "XGBoost",
}


# --------------------------------------------------------------------------- building
def _preprocessor(features: list[str]) -> ColumnTransformer:
    num = [c for c in NUMERIC_COLUMNS if c in features] + (["SeniorCitizen"] if "SeniorCitizen" in features else [])
    cat = [c for c in CATEGORICAL_COLUMNS if c in features and c != "SeniorCitizen"]
    return ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
         ("cat", OneHotEncoder(categories=[list(FIELD_BY_NAME[c].allowed) for c in cat],
                               handle_unknown="ignore", sparse_output=False), cat)],
        remainder="drop", verbose_feature_names_out=False)


def _estimators() -> dict[str, Any]:
    est: dict[str, Any] = {
        "linear": LinearRegression(),
        "ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "lasso": LassoCV(cv=5, random_state=SEED, max_iter=20_000),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5,
                                               n_jobs=-1, random_state=SEED),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                           l2_regularization=1.0, random_state=SEED),
    }
    try:
        from xgboost import XGBRegressor
        est["xgboost"] = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.9,
                                      colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                                      n_jobs=-1, verbosity=0)
    except Exception:  # xgboost is optional for this module
        pass
    return est


def build_model(spec: TargetSpec, key: str) -> Any:
    pipe = Pipeline([("prep", _preprocessor(spec.features)), ("model", _estimators()[key])])
    if spec.log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


# --------------------------------------------------------------------------- metrics
def regression_metrics(y: np.ndarray, pred: np.ndarray, n_features: int) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    n = len(y)
    r2 = r2_score(y, pred)
    nz = y > 0
    return {
        "r2": float(r2),
        "adj_r2": float(1 - (1 - r2) * (n - 1) / max(n - n_features - 1, 1)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "median_ae": float(np.median(np.abs(y - pred))),
        "mape": float(np.mean(np.abs((y[nz] - pred[nz]) / y[nz]))) if nz.any() else float("nan"),
    }


def conformal_halfwidth(residuals: np.ndarray, coverage: float = INTERVAL_COVERAGE) -> float:
    r = np.sort(np.abs(np.asarray(residuals, float)))
    n = len(r)
    k = min(int(np.ceil((n + 1) * coverage)) - 1, n - 1)
    return float(r[k])


def interval(pred: np.ndarray, halfwidth: float, log_scale: bool) -> tuple[np.ndarray, np.ndarray]:
    """Additive interval, or multiplicative (computed on log1p scale) for skewed targets."""
    pred = np.asarray(pred, float)
    if log_scale:
        lp = np.log1p(pred)
        return np.expm1(lp - halfwidth), np.expm1(lp + halfwidth)
    return np.clip(pred - halfwidth, 0, None), pred + halfwidth


# --------------------------------------------------------------------------- report
@dataclass
class RegressionResult:
    target: str
    trained_at: str
    fingerprint: str
    n_train: int
    n_test: int
    best: str
    leaderboard: pd.DataFrame                       # one row per model
    test_frame: pd.DataFrame                        # X_test + y + one prediction column per model
    oof: dict[str, np.ndarray]                      # out-of-fold train predictions per model
    y_train: np.ndarray
    models: dict[str, Any]                          # fitted on the full training split
    halfwidth: dict[str, float]                     # conformal 90% half-width per model
    importance: pd.DataFrame                        # permutation importance of the best model
    coefficients: pd.DataFrame                      # ridge coefficients (transformed features)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> TargetSpec:
        return TARGETS[self.target]

    def predict(self, records: pd.DataFrame | dict[str, Any] | list[dict[str, Any]],
                model: str | None = None) -> pd.DataFrame:
        """Point prediction and 90% interval for each record (all models, or one)."""
        frame = pd.DataFrame([records] if isinstance(records, dict) else records)
        frame = _coerce(frame, self.spec.features)
        keys = [model] if model else list(self.models)
        out = []
        for k in keys:
            p = np.clip(self.models[k].predict(frame[self.spec.features]), 0, None)
            low, high = interval(p, self.halfwidth[k], self.spec.log_target)
            out.append(pd.DataFrame({"model": k, "row": range(len(frame)), "prediction": p,
                                     "low": low, "high": high}))
        return pd.concat(out, ignore_index=True)


def _coerce(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for c in features:
        if c not in frame.columns:
            frame[c] = np.nan
    for c in [*NUMERIC_COLUMNS, "SeniorCitizen"]:
        if c in frame.columns:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def train_target(target: str, df: pd.DataFrame | None = None, *, fingerprint: str = "",
                 models: list[str] | None = None,
                 log: Callable[[str], None] = print) -> RegressionResult:
    spec = TARGETS[target]
    if df is None:
        df, _ = load_training_data()
    df = _coerce(df, spec.features)
    df = df.dropna(subset=[target]).reset_index(drop=True)
    X, y = df[spec.features], df[target].to_numpy(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)

    keys = models or list(_estimators())
    folds = list(KFold(CV_FOLDS, shuffle=True, random_state=SEED).split(X_tr))
    n_feat = len(_preprocessor(spec.features).fit(X_tr).get_feature_names_out())
    rows, fitted, oof, half, test_frame = [], {}, {}, {}, X_te.copy()
    test_frame["actual"] = y_te
    for k in keys:
        t0 = time.perf_counter()
        pred_oof = np.zeros(len(y_tr))
        fold_r2 = []
        for tr_idx, va_idx in folds:
            m = build_model(spec, k).fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
            pred_oof[va_idx] = m.predict(X_tr.iloc[va_idx])
            fold_r2.append(r2_score(y_tr[va_idx], pred_oof[va_idx]))
        model = build_model(spec, k).fit(X_tr, y_tr)
        pred = np.clip(model.predict(X_te), 0, None)
        if spec.log_target:
            h = conformal_halfwidth(np.log1p(y_tr) - np.log1p(np.clip(pred_oof, 0, None)))
        else:
            h = conformal_halfwidth(y_tr - pred_oof)
        low, high = interval(pred, h, spec.log_target)
        coverage = float(np.mean((y_te >= low) & (y_te <= high)))
        rows.append({"model": k, "label": MODEL_LABELS[k],
                     "cv_r2_mean": float(np.mean(fold_r2)), "cv_r2_std": float(np.std(fold_r2)),
                     **{f"test_{name}": v for name, v in regression_metrics(y_te, pred, n_feat).items()},
                     "interval_halfwidth": float(np.exp(h)) if spec.log_target else h,
                     "interval_coverage": coverage,
                     "fit_seconds": time.perf_counter() - t0})
        fitted[k], oof[k], half[k] = model, pred_oof, h
        test_frame[k] = pred
        log(f"  {target:<15} {MODEL_LABELS[k]:<18} CV R2 {np.mean(fold_r2):.3f} "
            f"test R2 {rows[-1]['test_r2']:.3f}  RMSE {rows[-1]['test_rmse']:.2f}")

    board = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    best = str(board.loc[0, "model"])

    imp = permutation_importance(fitted[best], X_te, y_te, scoring="r2", n_repeats=5,
                                 random_state=SEED, n_jobs=1)
    importance = (pd.DataFrame({"feature": spec.features, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .assign(label=lambda d: d["feature"].map(lambda c: FIELD_BY_NAME[c].label))
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    coefficients = pd.DataFrame(columns=["feature", "coefficient"])
    if "ridge" in fitted:
        ridge = fitted["ridge"]
        pipe = ridge.regressor_ if spec.log_target else ridge
        coefficients = (pd.DataFrame({"feature": pipe.named_steps["prep"].get_feature_names_out(),
                                      "coefficient": pipe.named_steps["model"].coef_})
                        .sort_values("coefficient", key=np.abs, ascending=False).reset_index(drop=True))

    return RegressionResult(
        target=target, trained_at=_now(), fingerprint=fingerprint, n_train=len(y_tr), n_test=len(y_te),
        best=best, leaderboard=board, test_frame=test_frame.reset_index(drop=True), oof=oof,
        y_train=y_tr, models=fitted, halfwidth=half, importance=importance, coefficients=coefficients,
        meta={"artifact_version": ARTIFACT_VERSION, "sklearn": sklearn.__version__,
              "features": spec.features, "log_target": spec.log_target, "cv_folds": CV_FOLDS,
              "test_size": TEST_SIZE, "coverage_target": INTERVAL_COVERAGE, "seed": SEED})


# --------------------------------------------------------------------------- persistence
def _artifact_path(target: str):
    return config.ARTIFACTS_DIR / "regression" / f"{target}.joblib"


def load_or_train(target: str, *, retrain: bool = False,
                  log: Callable[[str], None] = lambda *_: None) -> RegressionResult:
    """Return cached results when the training data and library versions are unchanged."""
    fp = file_fingerprint(config.DATA_PATH)
    path = _artifact_path(target)
    if path.exists() and not retrain:
        try:
            res: RegressionResult = joblib.load(path)
            if (res.fingerprint == fp and res.meta.get("artifact_version") == ARTIFACT_VERSION
                    and res.meta.get("sklearn") == sklearn.__version__):
                return res
        except Exception:  # stale or incompatible pickle - retrain
            pass
    res = train_target(target, fingerprint=fp, log=log)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(res, path)
    return res


# --------------------------------------------------------------------------- analysis helpers
def partial_dependence(res: RegressionResult, feature: str, model: str | None = None,
                       sample: int = 400) -> pd.DataFrame:
    """Average model prediction when ``feature`` is set to each value (others unchanged)."""
    model = model or res.best
    base = res.test_frame[res.spec.features].sample(min(sample, len(res.test_frame)), random_state=SEED)
    f = FIELD_BY_NAME[feature]
    if f.kind == "number":
        lo, hi = np.nanpercentile(res.test_frame[feature].astype(float), [2, 98])
        values: list[Any] = list(np.round(np.linspace(lo, hi, 25), 2))
    else:
        values = list(f.allowed)
    rows = []
    for v in values:
        X = base.copy()
        X[feature] = v
        rows.append({feature: v, "prediction": float(np.mean(res.models[model].predict(X)))})
    return pd.DataFrame(rows)


def revenue_curve(monthly_bill: float | np.ndarray, churn_prob: float | np.ndarray,
                  horizon: int = 24) -> pd.DataFrame:
    """Expected retention and revenue per month, treating churn_prob as a monthly hazard."""
    bill = np.atleast_1d(np.asarray(monthly_bill, float))
    p = np.clip(np.atleast_1d(np.asarray(churn_prob, float)), 0, 1)
    months = np.arange(1, horizon + 1)
    surv = (1 - p)[None, :] ** months[:, None]                  # months x customers
    expected = (surv * bill[None, :]).sum(axis=1)
    no_churn = np.full(horizon, bill.sum())
    return pd.DataFrame({
        "month": months,
        "expected_active": surv.sum(axis=1),
        "expected_revenue": expected,
        "revenue_if_no_churn": no_churn,
        "cumulative_expected": np.cumsum(expected),
        "cumulative_if_no_churn": np.cumsum(no_churn),
    })


def expected_revenue(monthly_bill: np.ndarray, churn_prob: np.ndarray, horizon: int = 12) -> np.ndarray:
    """Per-customer expected revenue over the horizon (geometric series, closed form)."""
    q = 1 - np.clip(np.asarray(churn_prob, float), 0, 1)
    bill = np.asarray(monthly_bill, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        series = np.where(q < 1, q * (1 - q ** horizon) / (1 - q), horizon)
    return bill * series


def main() -> None:
    t0 = time.perf_counter()
    for t in TARGETS:
        print(f"Training regression models for {t}...")
        res = load_or_train(t, retrain=True, log=print)
        b = res.leaderboard.iloc[0]
        print(f"  -> best: {MODEL_LABELS[res.best]} (CV R2 {b.cv_r2_mean:.3f}, test R2 {b.test_r2:.3f}, "
              f"90% interval coverage {b.interval_coverage:.1%})")
    print(f"Done in {time.perf_counter() - t0:.0f}s. Artifacts in {config.ARTIFACTS_DIR / 'regression'}")


if __name__ == "__main__":
    main()
