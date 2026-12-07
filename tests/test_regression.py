"""Regression models and revenue forecasting."""

import numpy as np
import pytest

from retentioniq.models import regression as rg

RECORD = {"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 12,
          "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
          "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
          "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
          "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 90.0,
          "TotalCharges": 1080.0}


@pytest.fixture(scope="module", params=list(rg.TARGETS))
def result(request):
    return rg.train_target(request.param, models=["ridge", "gradient_boosting"], log=lambda *_: None)


def test_no_target_leakage():
    for t, spec in rg.TARGETS.items():
        assert t not in spec.features
        if t in ("tenure", "MonthlyCharges"):
            assert "TotalCharges" not in spec.features


def test_models_beat_baseline_and_intervals_cover(result):
    board = result.leaderboard
    assert set(board["model"]) == {"ridge", "gradient_boosting"}
    assert board["test_r2"].max() > 0.5  # far above the mean-only baseline (R2 = 0)
    assert board["interval_coverage"].between(0.8, 0.98).all()
    assert result.best == board.iloc[0]["model"]


def test_predict_returns_interval(result):
    out = result.predict(RECORD)
    assert len(out) == 2
    assert (out["low"] <= out["prediction"]).all() and (out["prediction"] <= out["high"]).all()
    assert (out["prediction"] >= 0).all()


def test_partial_dependence(result):
    pdp = rg.partial_dependence(result, "Contract")
    assert list(pdp["Contract"]) == ["Month-to-month", "One year", "Two year"]


def test_tenure_rises_with_contract_length():
    res = rg.train_target("tenure", models=["ridge"], log=lambda *_: None)
    pdp = rg.partial_dependence(res, "Contract").set_index("Contract")["prediction"]
    assert pdp["Month-to-month"] < pdp["One year"] < pdp["Two year"]


def test_revenue_math():
    curve = rg.revenue_curve(100.0, 0.25, horizon=12)
    assert curve["expected_active"].iloc[0] == pytest.approx(0.75)
    assert curve["cumulative_expected"].iloc[-1] == pytest.approx(
        rg.expected_revenue(np.array([100.0]), np.array([0.25]), 12)[0])
    assert rg.expected_revenue(np.array([50.0]), np.array([0.0]), 12)[0] == pytest.approx(600)
    assert rg.expected_revenue(np.array([50.0]), np.array([1.0]), 12)[0] == pytest.approx(0)
