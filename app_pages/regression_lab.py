import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from retentioniq.data.loader import load_training_data
from retentioniq.data.schema import FEATURE_COLUMNS, FIELD_BY_NAME, INTERNET_ADDON_COLUMNS, NO_INTERNET, NO_PHONE
from retentioniq.models import regression as rg
from ui import common
from ui.theme import INK_2, SEQUENTIAL, SERIES, layout

svc = common.service()
common.header("Regression & revenue forecasting",
              "Six regression models predict bill, tenure and lifetime revenue; combined with the churn "
              "model they forecast expected revenue per customer and for the whole portfolio.")

CFG = {"displayModeBar": False}
GREY = "#C3C2B7"


@st.cache_resource(show_spinner=False)
def results(target: str, _version: int = rg.ARTIFACT_VERSION) -> rg.RegressionResult:
    return rg.load_or_train(target)


@st.cache_data(show_spinner=False)
def portfolio(model_version: str) -> pd.DataFrame:
    df, _ = load_training_data()
    df = df.copy()
    df["churn_probability"] = svc.model.pipeline.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    return df


missing = [t for t in rg.TARGETS if not (rg.config.ARTIFACTS_DIR / "regression" / f"{t}.joblib").exists()]
if missing:
    with st.status("Training regression models (first run only, about a minute)...", expanded=False):
        for t in missing:
            st.write(f"Training {rg.TARGETS[t].label}...")
            results(t)
RES = {t: results(t) for t in rg.TARGETS}

tabs = st.tabs(["Model leaderboard", "Diagnostics", "Drivers", "Predict a customer", "Revenue forecast"])


def target_picker(key: str) -> rg.RegressionResult:
    t = st.segmented_control("Target", list(rg.TARGETS), default="tenure", key=key,
                             format_func=lambda k: rg.TARGETS[k].label) or "tenure"
    res = RES[t]
    common.note(html.escape(res.spec.description))
    return res


# ------------------------------------------------------------------ 1. leaderboard
with tabs[0]:
    res = target_picker("t_board")
    board, spec = res.leaderboard, res.spec
    best = board.iloc[0]
    common.kpi_row([
        common.kpi("Best model", rg.MODEL_LABELS[res.best], "chosen on cross-validated R², not on test"),
        common.kpi("Test R²", f"{best.test_r2:.3f}", f"CV {best.cv_r2_mean:.3f} ± {best.cv_r2_std:.3f}"),
        common.kpi("Test MAE", spec.fmt(best.test_mae), f"RMSE {spec.fmt(best.test_rmse)}"),
        common.kpi("90% interval", (f"×/÷ {best.interval_halfwidth:.2f}" if spec.log_target
                                    else f"± {spec.fmt(best.interval_halfwidth)}"),
                   f"test coverage {best.interval_coverage:.1%}"),
        common.kpi("Train / test", f"{res.n_train:,} / {res.n_test:,}", f"{rg.CV_FOLDS}-fold CV · seed {rg.SEED}"),
    ])
    c1, c2 = st.columns(2)
    order = board.sort_values("cv_r2_mean")
    fig = go.Figure()
    fig.add_bar(y=order["label"], x=order["cv_r2_mean"], orientation="h", name="CV R² (train)",
                error_x=dict(type="data", array=order["cv_r2_std"], color=INK_2, thickness=1),
                marker=dict(color=SERIES[0], cornerradius=3),
                hovertemplate="%{y}<br>CV R² %{x:.3f}<extra></extra>")
    fig.add_bar(y=order["label"], x=order["test_r2"], orientation="h", name="Test R²",
                marker=dict(color=SERIES[1], cornerradius=3),
                hovertemplate="%{y}<br>Test R² %{x:.3f}<extra></extra>")
    layout(fig, height=340, legend=True, title="R² by model (higher is better)", xtitle="R²")
    fig.update_layout(barmode="group")
    c1.plotly_chart(fig, width="stretch", config=CFG)

    fig = go.Figure()
    for i, (col, name) in enumerate([("test_mae", "MAE"), ("test_rmse", "RMSE")]):
        fig.add_bar(y=order["label"], x=order[col], orientation="h", name=name,
                    marker=dict(color=SERIES[i * 2], cornerradius=3),
                    hovertemplate=f"%{{y}}<br>{name} %{{x:,.2f}}<extra></extra>")
    layout(fig, height=340, legend=True, title=f"Error by model (lower is better, {spec.unit})",
           xtitle=f"Error ({spec.unit})")
    fig.update_layout(barmode="group")
    c2.plotly_chart(fig, width="stretch", config=CFG)

    show = board[["label", "cv_r2_mean", "cv_r2_std", "test_r2", "test_adj_r2", "test_mae", "test_rmse",
                  "test_median_ae", "test_mape", "interval_halfwidth", "interval_coverage", "fit_seconds"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "label": "Model", "cv_r2_mean": st.column_config.NumberColumn("CV R²", format="%.3f"),
        "cv_r2_std": st.column_config.NumberColumn("CV R² std", format="%.3f"),
        "test_r2": st.column_config.NumberColumn("Test R²", format="%.3f"),
        "test_adj_r2": st.column_config.NumberColumn("Adj. R²", format="%.3f"),
        "test_mae": st.column_config.NumberColumn("MAE", format="%.2f"),
        "test_rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
        "test_median_ae": st.column_config.NumberColumn("Median AE", format="%.2f"),
        "test_mape": st.column_config.NumberColumn("MAPE", format="percent"),
        "interval_halfwidth": st.column_config.NumberColumn("90% PI ×/÷" if spec.log_target else "90% PI ±",
                                                            format="%.2f"),
        "interval_coverage": st.column_config.NumberColumn("PI coverage", format="percent"),
        "fit_seconds": st.column_config.NumberColumn("Fit time (s)", format="%.1f"),
    })
    st.caption("Prediction intervals are split-conformal: the 90th percentile of out-of-fold absolute "
               "residuals (on the log scale for lifetime revenue, so that interval is a multiplicative "
               "factor). Coverage is checked on the untouched test split.")

# ------------------------------------------------------------------ 2. diagnostics
with tabs[1]:
    res = target_picker("t_diag")
    spec = res.spec
    model = st.selectbox("Model", list(res.models), index=list(res.models).index(res.best),
                         format_func=lambda k: rg.MODEL_LABELS[k] + (" (best)" if k == res.best else ""))
    tf = res.test_frame
    y, p = tf["actual"].to_numpy(), tf[model].to_numpy()
    resid = y - p
    c1, c2 = st.columns(2)
    lim = [0, float(max(y.max(), p.max()) * 1.03)]
    fig = go.Figure()
    fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, dash="dot", width=1),
                    hoverinfo="skip", name="perfect")
    fig.add_scatter(x=p, y=y, mode="markers", name="customers",
                    marker=dict(color=tf["Contract"].map({"Month-to-month": SERIES[1], "One year": SERIES[0],
                                                          "Two year": SERIES[2]}).tolist(), size=5, opacity=0.55),
                    text=tf["Contract"],
                    hovertemplate="Predicted %{x:,.1f}<br>Actual %{y:,.1f}<br>%{text}<extra></extra>")
    layout(fig, height=380, title="Actual vs predicted (test set) · colour = contract",
           xtitle=f"Predicted ({spec.unit})", ytitle=f"Actual ({spec.unit})")
    c1.plotly_chart(fig, width="stretch", config=CFG)

    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=INK_2, width=1))
    fig.add_scatter(x=p, y=resid, mode="markers", marker=dict(color=SERIES[0], size=5, opacity=0.45),
                    hovertemplate="Predicted %{x:,.1f}<br>Residual %{y:,.1f}<extra></extra>")
    order_p = np.sort(p)
    lo_b, hi_b = rg.interval(order_p, res.halfwidth[model], spec.log_target)
    for band in (hi_b - order_p, lo_b - order_p):
        fig.add_scatter(x=order_p, y=band, mode="lines", line=dict(color=SERIES[1], dash="dot", width=1),
                        hoverinfo="skip")
    layout(fig, height=380, title="Residuals vs predicted · dotted = 90% interval",
           xtitle=f"Predicted ({spec.unit})", ytitle="Actual − predicted")
    c2.plotly_chart(fig, width="stretch", config=CFG)

    c3, c4 = st.columns(2)
    fig = go.Figure(go.Histogram(x=resid, nbinsx=50, marker=dict(color=SERIES[0]),
                                 hovertemplate="%{x}<br>%{y} customers<extra></extra>"))
    layout(fig, height=320, title=f"Residual distribution · mean {resid.mean():,.2f}",
           xtitle="Actual − predicted", ytitle="Customers")
    c3.plotly_chart(fig, width="stretch", config=CFG)

    seg = (tf.assign(abs_err=np.abs(resid)).groupby("Contract", observed=True)
           .agg(mae=("abs_err", "mean"), n=("abs_err", "size")).reset_index())
    fig = go.Figure(go.Bar(x=seg["Contract"], y=seg["mae"], marker=dict(color=SERIES[2], cornerradius=4),
                           text=[f"{v:,.1f}" for v in seg["mae"]], textposition="outside",
                           customdata=seg["n"], hovertemplate="%{x}<br>MAE %{y:,.2f}<br>n=%{customdata}<extra></extra>"))
    layout(fig, height=320, title="Error by contract type (where the model struggles)",
           ytitle=f"MAE ({spec.unit})")
    c4.plotly_chart(fig, width="stretch", config=CFG)

    st.markdown("**Largest misses on the test set**")
    worst = tf.assign(predicted=p, error=resid).reindex(np.argsort(-np.abs(resid))).head(10)
    st.dataframe(worst[["actual", "predicted", "error", "Contract", "InternetService", "PaymentMethod"]
                       + [c for c in ("tenure", "MonthlyCharges") if c in worst.columns]],
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. drivers
with tabs[2]:
    res = target_picker("t_drv")
    spec = res.spec
    c1, c2 = st.columns(2)
    imp = res.importance.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["label"], orientation="h",
                           error_x=dict(type="data", array=imp["std"], color=INK_2, thickness=1),
                           marker=dict(color=SERIES[0], cornerradius=3),
                           hovertemplate="%{y}<br>R² drop %{x:.3f}<extra></extra>"))
    layout(fig, height=420, title=f"Permutation importance · {rg.MODEL_LABELS[res.best]}",
           xtitle="Drop in test R² when the column is shuffled")
    c1.plotly_chart(fig, width="stretch", config=CFG)

    coef = res.coefficients.head(14).iloc[::-1]
    if not coef.empty:
        unit = "log-$" if spec.log_target else spec.unit
        fig = go.Figure(go.Bar(x=coef["coefficient"], y=coef["feature"], orientation="h",
                               marker=dict(color=[SERIES[1] if v > 0 else SERIES[0] for v in coef["coefficient"]],
                                           cornerradius=3),
                               hovertemplate="%{y}<br>%{x:+.3f}<extra></extra>"))
        layout(fig, height=420, title=f"Ridge coefficients (largest 14, {unit})",
               xtitle="Effect on prediction (numeric columns per 1 std)")
        c2.plotly_chart(fig, width="stretch", config=CFG)

    st.markdown("**Partial dependence** - the model's average prediction as one input changes")
    p1, p2 = st.columns([1, 3])
    feat = p1.selectbox("Input", list(res.importance["feature"]),
                        format_func=lambda c: FIELD_BY_NAME[c].label, key="pd_feat")
    pmodel = p1.selectbox("Model", list(res.models), index=list(res.models).index(res.best),
                          format_func=lambda k: rg.MODEL_LABELS[k], key="pd_model")
    pdp = rg.partial_dependence(res, feat, pmodel)
    if FIELD_BY_NAME[feat].kind == "number":
        fig = go.Figure(go.Scatter(x=pdp[feat], y=pdp["prediction"], mode="lines+markers",
                                   line=dict(color=SERIES[0], width=2), marker=dict(size=5),
                                   hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>"))
    else:
        fig = go.Figure(go.Bar(x=pdp[feat].astype(str), y=pdp["prediction"],
                               marker=dict(color=SERIES[0], cornerradius=4),
                               text=[f"{v:,.1f}" for v in pdp["prediction"]], textposition="outside",
                               hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>"))
    layout(fig, height=320, xtitle=FIELD_BY_NAME[feat].label, ytitle=f"Avg. predicted {spec.label.lower()}")
    p2.plotly_chart(fig, width="stretch", config=CFG)
    p1.caption("Associations learned from historical data, not causal effects.")

# ------------------------------------------------------------------ 4. predict a customer
with tabs[3]:
    def pick(col, name, index=0, key=None):
        f = FIELD_BY_NAME[name]
        return col.selectbox(f.label, list(f.allowed), index=index, key=key or f"rg_{name}")

    with st.form("rg_form", border=True):
        a1, a2, a3, a4 = st.columns(4)
        tenure = a1.number_input("Tenure (months)", 0, 120, 8, key="rg_tenure")
        monthly = a2.number_input("Actual monthly bill ($)", 0.0, 1000.0, 85.0, step=0.5, key="rg_monthly")
        contract = pick(a3, "Contract")
        payment = pick(a4, "PaymentMethod")
        b1, b2, b3, b4, b5 = st.columns(5)
        gender = pick(b1, "gender")
        senior = b2.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No", key="rg_sen")
        partner = pick(b3, "Partner", 1)
        dependents = pick(b4, "Dependents", 1)
        paperless = pick(b5, "PaperlessBilling")
        s1, s2, s3 = st.columns(3)
        phone = pick(s1, "PhoneService")
        multiple = s2.selectbox("Multiple lines", ["No", "Yes", NO_PHONE], key="rg_ml",
                                help=f"Use '{NO_PHONE}' when phone service is No.")
        internet = s3.selectbox("Internet service", list(FIELD_BY_NAME["InternetService"].allowed), index=1,
                                key="rg_inet")
        addon_cols = st.columns(6)
        addons = {n: c.selectbox(FIELD_BY_NAME[n].label, ["No", "Yes"], key=f"rg_{n}")
                  for c, n in zip(addon_cols, INTERNET_ADDON_COLUMNS, strict=True)}
        horizon = st.slider("Forecast horizon (months)", 6, 36, 24, key="rg_h")
        submitted = st.form_submit_button("Predict", type="primary")

    if internet == "No":
        addons = dict.fromkeys(INTERNET_ADDON_COLUMNS, NO_INTERNET)
    if phone == "No":
        multiple = NO_PHONE
    elif multiple == NO_PHONE:
        multiple = "No"
    record = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
              "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
              **addons, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
              "MonthlyCharges": monthly, "TotalCharges": round(monthly * tenure, 2)}

    if not submitted and "rg_last" not in st.session_state:
        common.empty_state("Fill in a profile and press Predict",
                           "You will get predictions from every model with 90% intervals, the churn risk, "
                           "and an expected-revenue forecast.")
    else:
        if submitted:
            st.session_state["rg_last"] = (record, horizon)
        record, horizon = st.session_state["rg_last"]
        X = pd.DataFrame([record])
        churn_p = float(svc.model.pipeline.predict_proba(X[FEATURE_COLUMNS])[:, 1][0])
        preds = {t: RES[t].predict(record) for t in rg.TARGETS}
        best = {t: preds[t][preds[t]["model"] == RES[t].best].iloc[0] for t in rg.TARGETS}

        bill_gap = record["MonthlyCharges"] - best["MonthlyCharges"].prediction
        exp12 = float(rg.expected_revenue(np.array([record["MonthlyCharges"]]), np.array([churn_p]), 12)[0])
        common.kpi_row([
            common.kpi("Churn risk (classifier)", f"{churn_p:.0%}", f"model {svc.model.version}"),
            common.kpi("Predicted fair bill", f"${best['MonthlyCharges'].prediction:,.2f}",
                       f"actual ${record['MonthlyCharges']:,.2f} · gap {bill_gap:+,.2f}"),
            common.kpi("Predicted tenure", f"{best['tenure'].prediction:,.0f} mo",
                       f"90% range {best['tenure'].low:,.0f}-{best['tenure'].high:,.0f}"),
            common.kpi("Predicted lifetime revenue", f"${best['TotalCharges'].prediction:,.0f}",
                       f"90% range ${best['TotalCharges'].low:,.0f}-${best['TotalCharges'].high:,.0f}"),
            common.kpi("Expected revenue, next 12 mo", f"${exp12:,.0f}",
                       f"vs ${record['MonthlyCharges'] * 12:,.0f} if retained (est.)"),
        ])
        if abs(bill_gap) > 2 * RES["MonthlyCharges"].halfwidth[RES["MonthlyCharges"].best]:
            common.note(f"The actual bill is <b>{abs(bill_gap):,.2f} {'above' if bill_gap > 0 else 'below'}</b> "
                        "what this service bundle usually costs - check the inputs or the pricing.", "warn")

        c1, c2 = st.columns(2)
        curve = rg.revenue_curve(record["MonthlyCharges"], churn_p, horizon)
        fig = go.Figure()
        fig.add_scatter(x=curve["month"], y=curve["cumulative_if_no_churn"], mode="lines", name="If retained",
                        line=dict(color=GREY, dash="dot", width=2),
                        hovertemplate="Month %{x}<br>$%{y:,.0f}<extra></extra>")
        fig.add_scatter(x=curve["month"], y=curve["cumulative_expected"], mode="lines", name="Expected",
                        line=dict(color=SERIES[0], width=3), fill="tonexty", fillcolor="rgba(235,104,52,0.12)",
                        hovertemplate="Month %{x}<br>$%{y:,.0f}<extra></extra>")
        layout(fig, height=360, legend=True, title="Cumulative revenue forecast · shaded = revenue at risk",
               xtitle="Months from now", ytitle="Cumulative revenue ($)")
        c1.plotly_chart(fig, width="stretch", config=CFG)

        fig = go.Figure(go.Scatter(x=curve["month"], y=curve["expected_active"], mode="lines",
                                   line=dict(color=SERIES[1], width=3, shape="hv"),
                                   hovertemplate="Month %{x}<br>P(still a customer) %{y:.0%}<extra></extra>"))
        layout(fig, height=360, title="Probability the customer is still active",
               xtitle="Months from now", ytitle="Survival probability")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
        c2.plotly_chart(fig, width="stretch", config=CFG)

        st.markdown("**Every model's prediction** (dot = point estimate, bar = 90% interval)")
        cols = st.columns(3)
        for col, t in zip(cols, rg.TARGETS, strict=True):
            d = preds[t].assign(label=lambda x: x["model"].map(rg.MODEL_LABELS))
            fig = go.Figure(go.Scatter(
                x=d["prediction"], y=d["label"], mode="markers",
                marker=dict(size=11, color=[SERIES[1] if m == RES[t].best else SERIES[0] for m in d["model"]]),
                error_x=dict(type="data", symmetric=False, array=d["high"] - d["prediction"],
                             arrayminus=d["prediction"] - d["low"], color=GREY, thickness=2),
                hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>"))
            layout(fig, height=300, title=f"{rg.TARGETS[t].label} ({rg.TARGETS[t].unit})")
            col.plotly_chart(fig, width="stretch", config=CFG)
        st.caption("Orange = best model by cross-validated R². Churn probability is treated as a monthly "
                   "hazard for the forecast - an estimate, not an observed outcome.")

# ------------------------------------------------------------------ 5. portfolio forecast
with tabs[4]:
    pf = portfolio(svc.model.version)
    common.note("Applies the churn model to every customer in the reference data and projects expected "
                "revenue forward. Figures are <b>model-based estimates</b>.")
    f1, f2, f3 = st.columns(3)
    horizon = f1.slider("Horizon (months)", 6, 36, 12, key="pf_h")
    cut = f2.slider("Retention programme: cut churn risk of targeted customers by", 0, 50, 20, 5,
                    format="%d%%", key="pf_cut") / 100
    floor = f3.slider("Target customers with churn risk ≥", 0.1, 0.9, 0.5, 0.05, key="pf_floor")

    bill, p = pf["MonthlyCharges"].to_numpy(), pf["churn_probability"].to_numpy()
    p_new = np.where(p >= floor, p * (1 - cut), p)
    base, prog = rg.revenue_curve(bill, p, horizon), rg.revenue_curve(bill, p_new, horizon)
    exp_now = rg.expected_revenue(bill, p, horizon)
    exp_new = rg.expected_revenue(bill, p_new, horizon)
    no_churn = bill.sum() * horizon
    common.kpi_row([
        common.kpi("Current monthly revenue", common.money(bill.sum()), f"{len(pf):,} customers"),
        common.kpi(f"Expected revenue, {horizon} mo", common.money(exp_now.sum()),
                   f"{exp_now.sum() / no_churn:.0%} of the no-churn ceiling"),
        common.kpi("Revenue at risk", common.money(no_churn - exp_now.sum()), "expected loss to churn (est.)"),
        common.kpi("Protected by programme", common.money(exp_new.sum() - exp_now.sum()),
                   f"{int((p >= floor).sum()):,} customers targeted"),
        common.kpi(f"Customers active at month {horizon}", f"{base['expected_active'].iloc[-1]:,.0f}",
                   f"{prog['expected_active'].iloc[-1]:,.0f} with programme"),
    ])

    c1, c2 = st.columns([1.4, 1])
    fig = go.Figure()
    fig.add_scatter(x=base["month"], y=base["revenue_if_no_churn"], mode="lines", name="No churn (ceiling)",
                    line=dict(color=GREY, dash="dot", width=2), hovertemplate="Month %{x}<br>$%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=prog["month"], y=prog["expected_revenue"], mode="lines", name="With programme",
                    line=dict(color=SERIES[2], width=2), hovertemplate="Month %{x}<br>$%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=base["month"], y=base["expected_revenue"], mode="lines", name="Expected (today)",
                    line=dict(color=SERIES[0], width=3), hovertemplate="Month %{x}<br>$%{y:,.0f}<extra></extra>")
    layout(fig, height=380, legend=True, title="Monthly revenue forecast", xtitle="Months from now",
           ytitle="Revenue per month ($)")
    fig.update_layout(hovermode="x unified")
    c1.plotly_chart(fig, width="stretch", config=CFG)

    by = (pf.assign(expected=exp_now, ceiling=bill * horizon).groupby("Contract", observed=True)
          [["expected", "ceiling"]].sum().reset_index())
    by["at_risk"] = by["ceiling"] - by["expected"]
    fig = go.Figure()
    fig.add_bar(x=by["Contract"], y=by["expected"], name="Expected", marker=dict(color=SERIES[0]),
                hovertemplate="%{x}<br>Expected $%{y:,.0f}<extra></extra>")
    fig.add_bar(x=by["Contract"], y=by["at_risk"], name="At risk", marker=dict(color=SERIES[1]),
                hovertemplate="%{x}<br>At risk $%{y:,.0f}<extra></extra>")
    layout(fig, height=380, legend=True, title=f"{horizon}-month revenue by contract", ytitle="Revenue ($)")
    fig.update_layout(barmode="stack")
    c2.plotly_chart(fig, width="stretch", config=CFG)

    c3, c4 = st.columns(2)
    bands = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001], right=False)
    band_df = (pd.DataFrame({"band": bands.astype(str), "loss": bill * horizon - exp_now})
               .groupby("band", observed=True)["loss"].agg(["sum", "size"]).reset_index())
    fig = go.Figure(go.Bar(x=band_df["band"], y=band_df["sum"], customdata=band_df["size"],
                           marker=dict(color=SEQUENTIAL[4], cornerradius=3),
                           hovertemplate="Risk %{x}<br>At risk $%{y:,.0f}<br>%{customdata} customers<extra></extra>"))
    layout(fig, height=320, title="Where the revenue at risk sits (by churn-risk band)",
           xtitle="Churn probability", ytitle="Revenue at risk ($)")
    c3.plotly_chart(fig, width="stretch", config=CFG)

    fig = go.Figure(go.Histogram2dContour(
        x=pf["MonthlyCharges"], y=p, colorscale=[[0, "#FFFFFF"], [1, SEQUENTIAL[5]]], showscale=False,
        ncontours=14, hovertemplate="Bill $%{x}<br>Risk %{y:.0%}<extra></extra>"))
    layout(fig, height=320, title="Monthly bill vs churn risk (density)", xtitle="Monthly bill ($)",
           ytitle="Churn probability")
    fig.update_yaxes(tickformat=".0%")
    c4.plotly_chart(fig, width="stretch", config=CFG)

    st.markdown("**Highest expected losses** - customers to prioritise")
    top = (pf.assign(expected_revenue=exp_now, revenue_at_risk=bill * horizon - exp_now)
           .sort_values("revenue_at_risk", ascending=False).head(25))
    st.dataframe(top[["customerID", "churn_probability", "MonthlyCharges", "expected_revenue",
                      "revenue_at_risk", "Contract", "tenure", "InternetService"]],
                 hide_index=True, width="stretch", column_config={
                     "churn_probability": st.column_config.ProgressColumn("Churn risk", format="percent",
                                                                          min_value=0, max_value=1),
                     "MonthlyCharges": st.column_config.NumberColumn("Bill", format="$%.2f"),
                     "expected_revenue": st.column_config.NumberColumn(f"Expected {horizon} mo", format="$%.0f"),
                     "revenue_at_risk": st.column_config.NumberColumn("At risk", format="$%.0f")})
    st.download_button("Download full forecast (CSV)",
                       pf.assign(expected_revenue=exp_now.round(2),
                                 revenue_at_risk=(bill * horizon - exp_now).round(2),
                                 expected_revenue_with_programme=exp_new.round(2))
                       [["customerID", "churn_probability", "MonthlyCharges", "expected_revenue",
                         "revenue_at_risk", "expected_revenue_with_programme"]].to_csv(index=False),
                       file_name=f"revenue_forecast_{horizon}m.csv", mime="text/csv")
