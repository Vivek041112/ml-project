import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42

st.set_page_config(
    page_title="Telecom Churn & CLV Command Center",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

def engineer_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Apply Phase 4 leak-free feature engineering identically for batch and single-row scoring."""
    d = df_in.copy()
    d["charges_per_tenure"] = d["total_charges"] / np.maximum(d["tenure_months"], 1)
    d["un_escalated_complaints"] = d["complaints_filed"] * (d["complaint_escalated"] == "No").astype(int)
    d["has_un_escalated_complaint"] = (
        (d["complaints_filed"] >= 1) & (d["complaint_escalated"] == "No")
    ).astype(int)
    d["tenure_bin"] = pd.cut(
        d["tenure_months"],
        bins=[-1, 12, 24, 48, 75],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)
    addon_cols = [
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
    ]
    d["num_addons"] = sum((d[c] == "Yes").astype(int) for c in addon_cols)
    d["downtime_per_gb"] = d["network_downtime_hours"] / (d["avg_data_usage_gb"] + 1.0)
    return d


def build_feature_matrix(df_fe: pd.DataFrame, ref_columns: list[str] | None = None) -> pd.DataFrame:
    drop_cols = [c for c in ["customer_id", "date_of_activation", "churn", "customer_lifetime_value"] if c in df_fe.columns]
    X_raw = df_fe.drop(columns=drop_cols)
    cat_cols = X_raw.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    X_enc = pd.get_dummies(X_raw, columns=cat_cols, drop_first=(ref_columns is None), dtype=int)
    if ref_columns is not None:
        X_enc = X_enc.reindex(columns=ref_columns, fill_value=0)
    return X_enc


@st.cache_data
def load_cleaned_data() -> pd.DataFrame:
    project_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(project_dir, "telecom_churn_clv_cleaned.csv"),
        os.path.join(project_dir, "Telecom - Copy", "telecom_churn_clv_cleaned.csv"),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        st.error("Missing telecom_churn_clv_cleaned.csv in workspace.")
        st.stop()
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Training & calibrating production Churn + CLV models...")
def train_dashboard_models(df: pd.DataFrame) -> dict:
    df_fe = engineer_features(df)
    X = build_feature_matrix(df_fe)
    feature_cols = X.columns.tolist()

    y_clf = (df_fe["churn"] == "Yes").astype(int)
    y_reg = df_fe["customer_lifetime_value"].astype(float)
    fiber_flag = df_fe["fiber_cross_sold"] == "Yes"

    X_clf_tr, X_clf_te, y_clf_tr, y_clf_te, _, fib_te = train_test_split(
        X, y_clf, fiber_flag, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
    )
    X_cal_tr, X_cal_val, y_cal_tr, y_cal_val, _, fib_cal_val = train_test_split(
        X_clf_tr,
        y_clf_tr,
        fiber_flag.loc[X_clf_tr.index],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_clf_tr,
    )
    X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )

    # All baseline + tuned classifiers
    clf_models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "KNN (k=7)": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7))]),
        "Naive Bayes": Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
        "LR Balanced + Tuned (C=0.1)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "RF Balanced + Tuned (d=10, leaf=10)": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    clf_bench = []
    roc_curves = {}
    clf_test_probs = {}
    for name, mdl in clf_models.items():
        mdl.fit(X_clf_tr, y_clf_tr)
        prob = mdl.predict_proba(X_clf_te)[:, 1]
        pred = (prob >= 0.50).astype(int)
        clf_test_probs[name] = prob
        fpr, tpr, _ = roc_curve(y_clf_te, prob)
        roc_curves[name] = (fpr, tpr, roc_auc_score(y_clf_te, prob))
        clf_bench.append({
            "Model": name,
            "Accuracy": accuracy_score(y_clf_te, pred),
            "Precision": precision_score(y_clf_te, pred, zero_division=0),
            "Recall": recall_score(y_clf_te, pred),
            "F1": f1_score(y_clf_te, pred),
            "ROC-AUC": roc_auc_score(y_clf_te, prob),
        })

    threshold_calibrator = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    threshold_calibrator.fit(X_cal_tr, y_cal_tr)
    calibration_prob = threshold_calibrator.predict_proba(X_cal_val)[:, 1]

    def select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
        candidates = np.arange(0.05, 0.96, 0.01)
        eligible = []
        for candidate in candidates:
            predictions = (probabilities >= candidate).astype(int)
            recall = recall_score(y_true, predictions, zero_division=0)
            if recall >= 0.62:
                eligible.append(
                    (f1_score(y_true, predictions, zero_division=0), candidate)
                )
        return float(max(eligible)[1]) if eligible else 0.5

    rf_threshold = select_threshold(y_cal_val, calibration_prob)
    fiber_threshold = select_threshold(
        y_cal_val.loc[fib_cal_val],
        calibration_prob[fib_cal_val.to_numpy()],
    )

    # Regressors
    reg_models = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "KNN Regressor (k=7)": Pipeline([("scaler", StandardScaler()), ("reg", KNeighborsRegressor(n_neighbors=7))]),
        "RF Regressor Tuned (d=12, n=250)": RandomForestRegressor(
            n_estimators=250, max_depth=12, min_samples_leaf=1, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    reg_bench = []
    for name, mdl in reg_models.items():
        mdl.fit(X_reg_tr, y_reg_tr)
        pred = mdl.predict(X_reg_te)
        reg_bench.append({
            "Model": name,
            "R2": r2_score(y_reg_te, pred),
            "RMSE": root_mean_squared_error(y_reg_te, pred),
            "MAE": mean_absolute_error(y_reg_te, pred),
        })

    prod_clf = clf_models["RF Balanced + Tuned (d=10, leaf=10)"]
    prod_lr = clf_models["LR Balanced + Tuned (C=0.1)"]
    prod_reg = reg_models["RF Regressor Tuned (d=12, n=250)"]

    # Permutation importance on test sets
    perm_clf = permutation_importance(prod_clf, X_clf_te, y_clf_te, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    perm_reg = permutation_importance(prod_reg, X_reg_te, y_reg_te, scoring="r2", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1)

    clf_imp_df = pd.DataFrame({"Feature": feature_cols, "Importance": perm_clf.importances_mean}).sort_values("Importance", ascending=False).head(12)
    reg_imp_df = pd.DataFrame({"Feature": feature_cols, "Importance": perm_reg.importances_mean}).sort_values("Importance", ascending=False).head(10)

    # Full dataset predictions (for interactive portfolio exploration & matrix)
    scored_df = df_fe.copy()
    scored_df["pred_churn_prob"] = prod_clf.predict_proba(X)[:, 1]
    scored_df["pred_clv"] = prod_reg.predict(X)

    return {
        "feature_cols": feature_cols,
        "prod_clf": prod_clf,
        "prod_lr": prod_lr,
        "prod_reg": prod_reg,
        "clf_bench": pd.DataFrame(clf_bench).sort_values("ROC-AUC", ascending=False),
        "reg_bench": pd.DataFrame(reg_bench).sort_values("R2", ascending=False),
        "roc_curves": roc_curves,
        "X_clf_te": X_clf_te,
        "y_clf_te": y_clf_te,
        "fib_te": fib_te,
        "prob_rf_te": clf_test_probs["RF Balanced + Tuned (d=10, leaf=10)"],
        "prob_lr_te": clf_test_probs["LR Balanced + Tuned (C=0.1)"],
        "rf_threshold": rf_threshold,
        "fiber_threshold": fiber_threshold,
        "y_reg_te": y_reg_te,
        "pred_reg_te": prod_reg.predict(X_reg_te),
        "clf_imp_df": clf_imp_df,
        "reg_imp_df": reg_imp_df,
        "scored_df": scored_df,
        "df_te_meta": df_fe.loc[X_clf_te.index].copy(),
    }


df_clean = load_cleaned_data()
art = train_dashboard_models(df_clean)
scored_full = art["scored_df"]

# ==============================================================================
# SIDEBAR FILTERS & CONTROLS
# ==============================================================================
st.sidebar.title("📡 Control Panel")
st.sidebar.caption("Filter subscriber portfolio & calibrate churn cutoff")

zones = st.sidebar.multiselect("Customer Zone", sorted(scored_full["customer_zone"].unique()), default=sorted(scored_full["customer_zone"].unique()))
plans = st.sidebar.multiselect("Plan Type", sorted(scored_full["plan_type"].unique()), default=sorted(scored_full["plan_type"].unique()))
contracts = st.sidebar.multiselect("Contract Type", sorted(scored_full["contract_type"].unique()), default=sorted(scored_full["contract_type"].unique()))
internets = st.sidebar.multiselect("Internet Service", sorted(scored_full["internet_service"].unique()), default=sorted(scored_full["internet_service"].unique()))
fiber_opt = st.sidebar.radio("Fiber Cross-Sold Segment", ["All", "Legacy (No)", "Fiber (Yes)"], index=0)

st.sidebar.markdown("---")
threshold = st.sidebar.slider(
    "Global Churn Threshold", 0.05, 0.95, float(art["rf_threshold"]), 0.01
)
use_fib_calib = st.sidebar.checkbox(
    f"Use validation-calibrated Fiber cutoff (t = {art['fiber_threshold']:.2f})",
    value=False,
)
fib_threshold = art["fiber_threshold"] if use_fib_calib else threshold

# Apply filters
mask = (
    scored_full["customer_zone"].isin(zones)
    & scored_full["plan_type"].isin(plans)
    & scored_full["contract_type"].isin(contracts)
    & scored_full["internet_service"].isin(internets)
)
if fiber_opt == "Legacy (No)":
    mask &= scored_full["fiber_cross_sold"] == "No"
elif fiber_opt == "Fiber (Yes)":
    mask &= scored_full["fiber_cross_sold"] == "Yes"

view_df = scored_full.loc[mask].copy()
if view_df.empty:
    st.warning("No subscribers match the current sidebar filters. Please widen your selection.")
    st.stop()

eff_thresh = np.where(view_df["fiber_cross_sold"] == "Yes", fib_threshold, threshold)
view_df["pred_churn_flag"] = (view_df["pred_churn_prob"] >= eff_thresh).astype(int)
clv_split = float(scored_full["pred_clv"].median())
view_df["Risk_Tier"] = np.where(view_df["pred_churn_flag"] == 1, "High Risk", "Low Risk")
view_df["Value_Tier"] = np.where(view_df["pred_clv"] >= clv_split, "High CLV", "Low CLV")
view_df["Priority_Quadrant"] = view_df["Risk_Tier"] + " | " + view_df["Value_Tier"]

# ==============================================================================
# HEADER & TOP KPI ROW
# ==============================================================================
st.title("Telecom Churn & CLV Decision Dashboard")
st.caption("Capstone Analytics — Reconciled Base: 10,120 Subscribers | Dual-Model Engine: Tuned Balanced RF + Tuned RF Regressor")
st.caption("Historical back-test view. Predicted CLV is a value proxy, not a forecast of savings or profit.")

high_risk_high_clv = view_df[(view_df["Risk_Tier"] == "High Risk") & (view_df["Value_Tier"] == "High CLV")]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Filtered Subscribers", f"{len(view_df):,}", f"{len(view_df)/len(scored_full)*100:.1f}% of base")
k2.metric("Actual Churn Rate", f"{(view_df['churn']=='Yes').mean()*100:.2f}%", f"{(view_df['churn']=='Yes').sum():,} churned")
k3.metric("Predicted Flagged Risk", f"{view_df['pred_churn_flag'].mean()*100:.1f}%", f"Cutoff: {threshold:.2f}")
k4.metric("Avg Predicted CLV", f"${view_df['pred_clv'].mean():,.0f}", f"Median: ${view_df['pred_clv'].median():,.0f}")
k5.metric(
    "Priority Cohort (High Risk + High CLV)",
    f"{len(high_risk_high_clv):,}",
    f"Predicted CLV: ${high_risk_high_clv['pred_clv'].sum():,.0f}",
)

# ==============================================================================
# TABS
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Retention Priority Matrix",
    "2. Churn Drivers (Service vs Network)",
    "3. Model Benchmarks & Threshold Lab",
    "4. Fiber Drift & Fairness Audit",
    "5. Live Subscriber Predictor",
])

# ------------------------------------------------------------------------------
# TAB 1: RETENTION PRIORITY MATRIX
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("CFO Action Lens: Churn Risk × Predicted CLV Matrix")
    c_left, c_right = st.columns([1.35, 1])

    with c_left:
        sample_plot = view_df.sample(min(2000, len(view_df)), random_state=RANDOM_STATE)
        fig_quad = px.scatter(
            sample_plot,
            x="pred_churn_prob",
            y="pred_clv",
            color="Priority_Quadrant",
            hover_data=["customer_id", "contract_type", "plan_type", "tenure_months", "complaints_filed", "complaint_escalated"],
            opacity=0.65,
            color_discrete_map={
                "High Risk | High CLV": "#D62728",
                "High Risk | Low CLV": "#FF7F0E",
                "Low Risk | High CLV": "#2CA02C",
                "Low Risk | Low CLV": "#7F7F7F",
            },
            title=f"Subscriber Risk-Value Quadrant (Sampled {len(sample_plot):,} Accounts)",
            labels={"pred_churn_prob": "Predicted Churn Probability", "pred_clv": "Predicted CLV ($)"},
        )
        fig_quad.add_vline(x=threshold, line_dash="dash", line_color="black", annotation_text=f"Risk Cutoff ({threshold:.2f})")
        fig_quad.add_hline(y=clv_split, line_dash="dash", line_color="navy", annotation_text=f"Median CLV (${clv_split:,.0f})")
        fig_quad.update_layout(height=440, legend_title_text="Quadrant")
        st.plotly_chart(
            fig_quad,
            width="stretch",
            alt="Churn probability and predicted lifetime value identify high-risk, high-value subscribers",
        )

    with c_right:
        quad_summary = (
            view_df.groupby("Priority_Quadrant")
            .agg(
                Subscribers=("customer_id", "count"),
                Actual_Churn_Pct=("churn", lambda s: round((s == "Yes").mean() * 100, 1)),
                Avg_Pred_CLV=("pred_clv", lambda s: round(s.mean(), 0)),
                Total_CLV=("pred_clv", lambda s: round(s.sum(), 0)),
            )
            .reset_index()
            .sort_values("Total_CLV", ascending=False)
        )
        st.markdown("**Quadrant Breakdown & Recommended Levers**")
        st.dataframe(
            quad_summary,
            width="stretch",
            hide_index=True,
            alt="Subscriber counts, churn rates, and predicted value by retention priority quadrant",
        )
        st.info(
            "**Retention Playbook:**\n"
            "- **High Risk | High CLV:** Immediate proactive care escalation + 1-yr contract lock-in / security bundle.\n"
            "- **High Risk | Low CLV:** Automated zero-discount digital outreach (resolve ticket, fix billing friction).\n"
            "- **Low Risk | High CLV:** Protect margin—**no blanket discounts**.\n"
            "- **Low Risk | Low CLV:** Standard lifecycle messaging only."
        )

    st.markdown("#### Top 25 High-Risk, High-CLV Subscribers to Target First")
    top_targets = (
        high_risk_high_clv[
            ["customer_id", "customer_zone", "plan_type", "contract_type", "tenure_months",
             "complaints_filed", "complaint_escalated", "internet_service", "fiber_cross_sold",
             "pred_churn_prob", "pred_clv", "churn"]
        ]
        .sort_values(["pred_clv", "pred_churn_prob"], ascending=[False, False])
        .head(25)
    )
    st.dataframe(
        top_targets.round({"pred_churn_prob": 3, "pred_clv": 2}),
        width="stretch",
        hide_index=True,
        alt="Top high-risk, high-value subscribers prioritized for retention outreach",
    )
    st.download_button(
        "Download Filtered Priority List (CSV)",
        data=high_risk_high_clv.to_csv(index=False).encode("utf-8"),
        file_name="high_risk_high_clv_targets.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------------------
# TAB 2: CHURN DRIVERS (SERVICE VS NETWORK)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Separating Service-Experience Drivers from Network-Quality Factors")
    col_a, col_b = st.columns(2)

    with col_a:
        ct_comp = (
            view_df.groupby(["complaints_filed", "complaint_escalated"])["churn"]
            .apply(lambda s: round((s == "Yes").mean() * 100, 1))
            .unstack()
        )
        fig_comp = px.imshow(
            ct_comp,
            text_auto=True,
            color_continuous_scale="YlOrRd",
            title="Service Experience: Churn Rate (%) by Complaints × Escalated",
            labels={"x": "Complaint Escalated?", "y": "Complaints Filed", "color": "Churn %"},
        )
        fig_comp.update_layout(height=380)
        st.plotly_chart(
            fig_comp,
            width="stretch",
            alt="Churn rates are highest for customers with unresolved complaints",
        )

    with col_b:
        ct_plan = (
            view_df.groupby(["contract_type", "plan_type"])["churn"]
            .apply(lambda s: round((s == "Yes").mean() * 100, 1))
            .reset_index(name="Churn %")
        )
        fig_plan = px.bar(
            ct_plan,
            x="contract_type",
            y="Churn %",
            color="plan_type",
            barmode="group",
            text="Churn %",
            title="Contract Flexibility: Churn Rate (%) by Contract × Plan Type",
        )
        fig_plan.update_layout(height=380)
        st.plotly_chart(
            fig_plan,
            width="stretch",
            alt="Churn rates by contract and plan type show greater risk on flexible plans",
        )

    col_c, col_d = st.columns(2)
    with col_c:
        fig_clf_imp = px.bar(
            art["clf_imp_df"].iloc[::-1],
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 12 Churn Permutation Importances (Test ROC-AUC Drop)",
            color_discrete_sequence=["#D95F02"],
        )
        fig_clf_imp.update_layout(height=400)
        st.plotly_chart(
            fig_clf_imp,
            width="stretch",
            alt="Top features whose permutation most reduces churn ranking performance",
        )

    with col_d:
        fig_reg_imp = px.bar(
            art["reg_imp_df"].iloc[::-1],
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 CLV Permutation Importances (Test R² Drop)",
            color_discrete_sequence=["#1B9E77"],
        )
        fig_reg_imp.update_layout(height=400)
        st.plotly_chart(
            fig_reg_imp,
            width="stretch",
            alt="Top features whose permutation most reduces lifetime-value prediction performance",
        )

    st.caption(
        "Notice: Service-experience features (`un_escalated_complaints`, `has_un_escalated_complaint`, `contract_type`, `tenure_months`) "
        "dominate churn ranking power, while `network_downtime_hours` adds minimal marginal AUC drop—explaining why network dashboards missed the churn wave."
    )

# ------------------------------------------------------------------------------
# TAB 3: MODEL BENCHMARKS & THRESHOLD LAB
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Model Evaluation & Stretch Target-Bar Scorecard")
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Classification Benchmark (Test Set, N = 2,024, Default Cutoff = 0.50)**")
        st.dataframe(
            art["clf_bench"].round(4),
            width="stretch",
            hide_index=True,
            alt="Held-out churn classifier performance metrics",
        )
    with b2:
        st.markdown("**Regression Benchmark (CLV Test Set, N = 2,024)**")
        st.dataframe(
            art["reg_bench"].round(4),
            width="stretch",
            hide_index=True,
            alt="Held-out lifetime-value regressor performance metrics",
        )

    # Interactive threshold simulation on held-out test set
    y_te = art["y_clf_te"]
    p_te = art["prob_rf_te"]
    pred_te = (p_te >= threshold).astype(int)

    acc_t = accuracy_score(y_te, pred_te)
    prec_t = precision_score(y_te, pred_te, zero_division=0)
    rec_t = recall_score(y_te, pred_te)
    f1_t = f1_score(y_te, pred_te)
    auc_t = roc_auc_score(y_te, p_te)

    st.markdown(f"#### Interactive Threshold Simulator — Tuned Balanced RF (Current Cutoff = `{threshold:.2f}`)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy (Target ≥ 0.82)", f"{acc_t:.4f}", "Gap (noise/trade-off)")
    m2.metric("Precision", f"{prec_t:.4f}")
    m3.metric("Recall (Target ≥ 0.62)", f"{rec_t:.4f}", "MET" if rec_t >= 0.62 else "Below 0.62")
    m4.metric("F1 Score", f"{f1_t:.4f}")
    m5.metric("ROC-AUC (Target ≥ 0.79)", f"{auc_t:.4f}", "Gap (label noise)")

    p1, p2 = st.columns(2)
    with p1:
        fig_roc = go.Figure()
        for name, (fpr, tpr, score) in art["roc_curves"].items():
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({score:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random (0.500)"))
        fig_roc.update_layout(title="ROC Curves Across All Classifiers", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=400)
        st.plotly_chart(
            fig_roc,
            width="stretch",
            alt="ROC curves compare the churn classifiers across decision thresholds",
        )

    with p2:
        cm = confusion_matrix(y_te, pred_te)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: No", "Pred: Yes"],
            y=["Actual: No", "Actual: Yes"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix at Threshold = {threshold:.2f}",
        )
        fig_cm.update_layout(height=400)
        st.plotly_chart(
            fig_cm,
            width="stretch",
            alt="Confusion matrix shows churn predictions versus actual outcomes",
        )

    # Predicted vs Actual CLV
    fig_clv = px.scatter(
        x=art["y_reg_te"],
        y=art["pred_reg_te"],
        opacity=0.35,
        title=f"Tuned RF Regressor: Predicted vs. Actual CLV (R² = {r2_score(art['y_reg_te'], art['pred_reg_te']):.4f}, RMSE = {root_mean_squared_error(art['y_reg_te'], art['pred_reg_te']):.2f})",
        labels={"x": "Actual CLV ($)", "y": "Predicted CLV ($)"},
    )
    max_clv = float(max(art["y_reg_te"].max(), art["pred_reg_te"].max()))
    fig_clv.add_trace(go.Scatter(x=[0, max_clv], y=[0, max_clv], mode="lines", line=dict(color="red", dash="dash"), name="Ideal (y=x)"))
    fig_clv.update_layout(height=390)
    st.plotly_chart(
        fig_clv,
        width="stretch",
        alt="Predicted customer lifetime value tracks actual held-out lifetime value",
    )

# ------------------------------------------------------------------------------
# TAB 4: FIBER DRIFT & FAIRNESS AUDIT
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Special Requirement: Legacy vs. Fiber-Cross-Sold Segment Performance & Fairness")

    fib_mask = art["fib_te"].values
    seg_records = []
    for seg_name, m_seg, th_used in [
        ("Legacy (fiber=No)", ~fib_mask, threshold),
        ("Fiber (fiber=Yes) — Global Cutoff", fib_mask, threshold),
        (
            f"Fiber (fiber=Yes) — Validation-Calibrated Cutoff ({art['fiber_threshold']:.2f})",
            fib_mask,
            art["fiber_threshold"],
        ),
    ]:
        ys = art["y_clf_te"].values[m_seg]
        ps = art["prob_rf_te"][m_seg]
        pr = (ps >= th_used).astype(int)
        seg_records.append({
            "Segment": seg_name,
            "Test N": int(m_seg.sum()),
            "Actual Churn %": round(float(ys.mean() * 100), 2),
            "Threshold": th_used,
            "Accuracy": round(accuracy_score(ys, pr), 4),
            "Precision": round(precision_score(ys, pr, zero_division=0), 4),
            "Recall": round(recall_score(ys, pr), 4),
            "F1": round(f1_score(ys, pr), 4),
            "ROC-AUC": round(roc_auc_score(ys, ps), 4),
        })
    seg_df = pd.DataFrame(seg_records)
    st.dataframe(
        seg_df,
        width="stretch",
        hide_index=True,
        alt="Held-out churn performance separated into legacy and fiber-cross-sold segments",
    )

    fig_seg = px.bar(
        seg_df.melt(id_vars="Segment", value_vars=["ROC-AUC", "Recall", "Accuracy", "Precision"]),
        x="variable",
        y="value",
        color="Segment",
        barmode="group",
        text_auto=".3f",
        title="Legacy vs. Fiber Segment Metrics (Global vs. Calibrated Fiber Cutoff)",
    )
    fig_seg.update_layout(height=380, yaxis_title="Score", xaxis_title="Metric")
    st.plotly_chart(
        fig_seg,
        width="stretch",
        alt="Recall, accuracy, precision, and ROC-AUC compare legacy and fiber segments",
    )

    st.markdown("#### Demographic Fairness Audit (`senior_citizen` & `gender` on Held-Out Test Set)")
    te_meta = art["df_te_meta"].copy()
    te_meta["actual_churn"] = art["y_clf_te"].values
    te_meta["prob"] = art["prob_rf_te"]
    te_meta["pred"] = (te_meta["prob"] >= threshold).astype(int)

    fair_rows = []
    for attr in ["senior_citizen", "gender"]:
        for grp, sub in te_meta.groupby(attr):
            fair_rows.append({
                "Attribute": attr,
                "Subgroup": str(grp),
                "Test N": len(sub),
                "Actual Churn %": round(sub["actual_churn"].mean() * 100, 2),
                "Flagged Rate %": round(sub["pred"].mean() * 100, 2),
                "Recall": round(recall_score(sub["actual_churn"], sub["pred"]), 4),
                "ROC-AUC": round(roc_auc_score(sub["actual_churn"], sub["prob"]), 4),
            })
    st.dataframe(
        pd.DataFrame(fair_rows),
        width="stretch",
        hide_index=True,
        alt="Churn recall, flagged rates, and AUC by senior-citizen and gender groups",
    )

# ------------------------------------------------------------------------------
# TAB 5: LIVE SUBSCRIBER PREDICTOR
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("What-If Subscriber Scorer (Real-Time Churn + CLV Prediction)")
    st.caption("Adjust any subscriber profile below to compute Churn Probability, Predicted CLV, Priority Quadrant, and Retention Action.")

    with st.form("subscriber_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            in_zone = st.selectbox("Customer Zone", ["North", "South", "East", "West"])
            in_plan = st.selectbox("Plan Type", ["Prepaid", "Postpaid"])
            in_contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            in_tenure = st.slider("Tenure (Months)", 0, 72, 8)
        with c2:
            in_monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=180.0, value=88.0, step=1.0)
            in_total = st.number_input("Total Charges ($)", min_value=0.0, max_value=12000.0, value=float(max(in_tenure, 1) * 85.0), step=25.0)
            in_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            in_fiber = st.selectbox("Fiber Cross-Sold?", ["No", "Yes"])
        with c3:
            in_complaints = st.slider("Complaints Filed", 0, 6, 2)
            in_escalated = st.selectbox("Complaint Escalated?", ["No", "Yes"])
            in_downtime = st.slider("Network Downtime (Hours)", 0.0, 12.0, 2.5, 0.1)
            in_usage = st.slider("Avg Data Usage (GB)", 0.0, 80.0, 22.0, 0.5)
        with c4:
            in_senior = st.selectbox("Senior Citizen", [0, 1])
            in_gender = st.selectbox("Gender", ["Male", "Female"])
            in_payment = st.selectbox("Payment Method", ["Electronic Check", "Bank Transfer", "Credit Card", "Mailed Check"])
            in_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            in_tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Score Subscriber", type="primary")

    row_dict = {
        "customer_id": "SIM-0001",
        "gender": in_gender,
        "senior_citizen": in_senior,
        "partner": "No",
        "dependents": "No",
        "customer_zone": in_zone,
        "plan_type": in_plan,
        "tenure_months": in_tenure,
        "date_of_activation": "2025-01-01",
        "contract_type": in_contract,
        "paperless_billing": "Yes",
        "payment_method": in_payment,
        "monthly_charges": in_monthly,
        "total_charges": in_total,
        "internet_service": in_internet,
        "fiber_cross_sold": in_fiber,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "online_security": in_security,
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": in_tech,
        "streaming_tv": "No",
        "streaming_movies": "No",
        "avg_data_usage_gb": in_usage,
        "network_downtime_hours": in_downtime,
        "complaints_filed": in_complaints,
        "complaint_escalated": in_escalated,
    }
    sim_fe = engineer_features(pd.DataFrame([row_dict]))
    sim_X = build_feature_matrix(sim_fe, ref_columns=art["feature_cols"])
    sim_prob = float(art["prod_clf"].predict_proba(sim_X)[0, 1])
    sim_clv = float(art["prod_reg"].predict(sim_X)[0])
    sim_cutoff = art["fiber_threshold"] if (use_fib_calib and in_fiber == "Yes") else threshold
    sim_risk = "High Risk" if sim_prob >= sim_cutoff else "Low Risk"
    sim_val = "High CLV" if sim_clv >= clv_split else "Low CLV"

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted Churn Probability", f"{sim_prob*100:.1f}%", f"Cutoff: {sim_cutoff:.2f}")
    r2.metric("Risk Classification", sim_risk)
    r3.metric("Predicted CLV", f"${sim_clv:,.2f}", sim_val)
    r4.metric("Priority Tier", f"{sim_risk} | {sim_val}")

    if sim_risk == "High Risk" and sim_val == "High CLV":
        st.error("**Action:** Priority Retention Intervention — auto-escalate open complaints within 24 hrs and offer 1-year contract upgrade or security/tech-support bundle.")
    elif sim_risk == "High Risk" and sim_val == "Low CLV":
        st.warning("**Action:** Automated Low-Cost Outreach — send self-serve resolution / digital billing fix; avoid margin-eroding discounts.")
    elif sim_risk == "Low Risk" and sim_val == "High CLV":
        st.success("**Action:** Loyalty Protection — retain without blanket discounting.")
    else:
        st.info("**Action:** Baseline Monitoring — no proactive retention spend required.")
