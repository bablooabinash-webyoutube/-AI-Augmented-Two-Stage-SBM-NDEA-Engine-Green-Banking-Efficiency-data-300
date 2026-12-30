"""AI-Augmented Two-Stage SBM-NDEA Engine: Green Banking Efficiency (300 Branches).

Educational prototype using a SYNTHETIC 300-branch dataset.
Fixes:
- Loads version-matched scikit-learn surrogates + real held-out metrics from models/.
- Checks ACTUAL SBM frontier status (E0 >= 0.99 or zero slacks), never synthetic Archetype_A.
- Wires up both Random Forest AND MLP surrogates side-by-side in Tabs 3 & 4.
- Restores Tab 4's Executive Diagnostic & Action Plan and Network Benchmark Table.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "bank_efficiency_data.csv"
MODELS_DIR = ROOT / "models"
FEATURE_COLS = [
    "x1_OpCost",
    "x2_Staff",
    "z1_GreenDeposits",
    "z2_ESGAccounts",
    "y1_GreenRevenue",
    "y2_CarbonNPL",
]
SLACK_COLS = ["Slack_OpCost", "Slack_Staff", "Slack_Revenue", "Slack_CarbonNPL"]
ARCHETYPE_MAP = {
    "Archetype_A": "Efficient-Profile Group (Synthetic)",
    "Archetype_B": "Stage 1 Bottleneck",
    "Archetype_C": "Stage 2 Bottleneck",
}

st.set_page_config(page_title="Green Bank AI Engine (300 Branches)", page_icon="🌱", layout="wide")


def _clean_zero(val: float) -> float:
    return 0.0 if abs(float(val)) < 1e-9 else float(val)


def _ordinal(n: int) -> str:
    """Format integers properly as 1st, 2nd, 3rd, 53rd (never '53th')."""
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _is_on_frontier(row: pd.Series, e0_col: str) -> bool:
    """Check actual SBM frontier status — NEVER trust synthetic Archetype_A."""
    slacks_zero = all(abs(float(row[c])) <= 1e-6 for c in SLACK_COLS)
    return bool(float(row[e0_col]) >= 0.99 or slacks_zero)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["True_Archetype"] = df["True_Archetype"].replace(ARCHETYPE_MAP)
    return df


@st.cache_resource
def load_artifacts() -> tuple[dict, dict]:
    bundle = joblib.load(MODELS_DIR / "surrogates.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return bundle, metrics


try:
    df = load_data()
    bundle, metrics = load_artifacts()
except FileNotFoundError as exc:
    st.error(f"Missing required file: {exc}. Run `python train.py` first to generate `models/`.")
    st.stop()

rf_reg = bundle["rf_reg"]
mlp_reg = bundle["mlp_reg"]
rf_cls = bundle["rf_cls"]

# Sidebar controls
st.sidebar.title("Operational Control Panel")
st.sidebar.markdown("---")
selected_branch = st.sidebar.selectbox("Select Branch to Audit:", df["Branch_ID"].tolist())
branch_data = df[df["Branch_ID"] == selected_branch].iloc[0]

st.sidebar.markdown("---")
orientation_view = st.sidebar.radio(
    "Model Orientation View:",
    ["Non-Oriented (Charnes-Cooper)", "Input-Oriented (Cost/Risk)", "Output-Oriented (Revenue/Growth)"],
)
if "Input" in orientation_view:
    e0_col, e1_col, e2_col = "E0_Input", "E1_Input", "E2_Input"
elif "Output" in orientation_view:
    e0_col, e1_col, e2_col = "E0_Output", "E1_Output", "E2_Output"
else:
    e0_col, e1_col, e2_col = "E0_NonOriented", "E1_NonOriented", "E2_NonOriented"

st.sidebar.markdown("---")
st.sidebar.info(
    "Combines **Two-Stage SBM-NDEA** scores with **Random Forest & scikit-learn MLP** surrogates "
    "evaluated on a held-out 80/20 split (`n=240` train / `n=60` test)."
)

# Header
st.title("AI-Augmented Green Banking Engine (300 Branches)")
st.caption("Two-Stage Network SBM-NDEA Benchmarking & ML Surrogate Explorer")
st.warning(
    "**Synthetic Dataset Notice:** All 300 branches and `True_Archetype` labels are simulated for "
    "educational demonstration — not real bank data. Frontier status is checked from actual SBM "
    "scores and slacks (`E0 >= 0.99` or zero slacks), never from synthetic `Archetype_A`."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Branch Audit & Targets",
    "Network Insights, XAI & Validation",
    "Live AI Scenario Simulator",
    "Custom Bank Health Audit",
])

# --- TAB 1: BRANCH AUDIT ---
with tab1:
    eff_e0 = float(branch_data[e0_col]) * 100
    eff_e1 = float(branch_data[e1_col]) * 100
    eff_e2 = float(branch_data[e2_col]) * 100
    pattern_group = str(branch_data["True_Archetype"])
    on_frontier = _is_on_frontier(branch_data, e0_col)
    avg_net_eff = float(df[e0_col].mean()) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall SBM Efficiency (E0)", f"{eff_e0:.1f}%", delta=f"{eff_e0 - avg_net_eff:+.1f}% vs Avg")
    c2.metric("Stage 1 Efficiency (E1)", f"{eff_e1:.1f}%")
    c3.metric("Stage 2 Efficiency (E2)", f"{eff_e2:.1f}%")
    c4.metric("Frontier Status", "On Frontier" if on_frontier else "Needs Adjustments")
    st.caption(f"Synthetic pattern group: `{pattern_group}` (does not override actual SBM efficiency).")

    st.divider()
    st.subheader(f"Target Adjustments to Reach 100% SBM Efficiency ({selected_branch})")

    reduct_op = _clean_zero(branch_data["Reduct_%_OpCost"])
    reduct_st = _clean_zero(branch_data["Reduct_%_Staff"])
    expand_rev = _clean_zero(branch_data["Expand_%_Revenue"])
    mitig_npl = _clean_zero(branch_data["Mitigat_%_CarbonNPL"])

    if on_frontier:
        st.success("Operating on the efficient frontier (`E0 >= 0.99` or all slacks zero). No adjustments needed.")
    else:
        curr_op = float(branch_data["x1_OpCost"])
        curr_st = float(branch_data["x2_Staff"])
        curr_rv = float(branch_data["y1_GreenRevenue"])
        curr_np = float(branch_data["y2_CarbonNPL"])
        target_df = pd.DataFrame([
            {"Stage": "Stage 1 Input", "Metric": "Operational Cost ($M)", "Current": f"${curr_op:.2f}M", "Target": f"${curr_op * (1 - reduct_op / 100):.2f}M", "Adjustment": f"-{reduct_op:.1f}%"},
            {"Stage": "Stage 1 Input", "Metric": "Branch Staffing (FTE)", "Current": f"{curr_st:.1f} FTEs", "Target": f"{curr_st * (1 - reduct_st / 100):.1f} FTEs", "Adjustment": f"-{reduct_st:.1f}%"},
            {"Stage": "Stage 2 Output", "Metric": "Green Revenue ($M)", "Current": f"${curr_rv:.2f}M", "Target": f"${curr_rv * (1 + expand_rev / 100):.2f}M", "Adjustment": f"+{expand_rev:.1f}%"},
            {"Stage": "Stage 2 Risk Output", "Metric": "Carbon NPLs ($M)", "Current": f"${curr_np:.2f}M", "Target": f"${curr_np * (1 - mitig_npl / 100):.2f}M", "Adjustment": f"-{mitig_npl:.1f}%"},
        ])
        st.dataframe(target_df, width="stretch", hide_index=True)

    v_left, v_right = st.columns(2)
    with v_left:
        color_map = {
            "Efficient-Profile Group (Synthetic)": "#2ca02c",
            "Stage 1 Bottleneck": "#ff7f0e",
            "Stage 2 Bottleneck": "#d62728",
        }
        fig_scatter = px.scatter(
            df, x="x1_OpCost", y="y1_GreenRevenue", color="True_Archetype", size=e0_col,
            hover_data=["Branch_ID", e0_col],
            title="Op Cost vs. Green Revenue (Bubble Size = Efficiency)",
            labels={"x1_OpCost": "Op Cost ($M)", "y1_GreenRevenue": "Green Revenue ($M)"},
            color_discrete_map=color_map,
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=[branch_data["x1_OpCost"]], y=[branch_data["y1_GreenRevenue"]],
                mode="markers", marker=dict(size=18, color="yellow", symbol="star", line=dict(width=2, color="black")),
                name=f"Selected ({selected_branch})",
            )
        )
        st.plotly_chart(fig_scatter, width="stretch")

    with v_right:
        if not on_frontier:
            chart_df = pd.DataFrame([
                {"Metric": "OpCost Cut (%)", "Adjustment (%)": reduct_op},
                {"Metric": "Staff Cut (%)", "Adjustment (%)": reduct_st},
                {"Metric": "Revenue Boost (%)", "Adjustment (%)": expand_rev},
                {"Metric": "Carbon NPL Mitig. (%)", "Adjustment (%)": mitig_npl},
            ])
            fig_bar = px.bar(chart_df, x="Metric", y="Adjustment (%)", color="Metric", text_auto=".1f", title=f"Slack Improvement Targets ({selected_branch})")
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, width="stretch")
        else:
            st.info("No adjustment chart needed for frontier branches.")

# --- TAB 2: NETWORK INSIGHTS, XAI & HONEST VALIDATION ---
with tab2:
    st.subheader("Held-Out Surrogate Validation (80/20 Stratified Split, n=60 Test)")
    st.caption(metrics["note"])
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Efficiency Regression (`E0_NonOriented`, lower RMSE/MAE is better)**")
        st.dataframe(pd.DataFrame(metrics["regression_test"]), width="stretch", hide_index=True)
    with m2:
        st.markdown("**Pattern Group Classification (synthetic label)**")
        st.dataframe(pd.DataFrame(metrics["classification_test"]), width="stretch", hide_index=True)

    st.divider()
    n1, n2 = st.columns(2)
    with n1:
        arch_counts = df["True_Archetype"].value_counts().reset_index()
        arch_counts.columns = ["Synthetic Group", "Count"]
        fig_pie = px.pie(
            arch_counts, values="Count", names="Synthetic Group", title="Synthetic Group Breakdown",
            color="Synthetic Group",
            color_discrete_map={
                "Efficient-Profile Group (Synthetic)": "#2ca02c",
                "Stage 1 Bottleneck": "#ff7f0e",
                "Stage 2 Bottleneck": "#d62728",
            },
        )
        st.plotly_chart(fig_pie, width="stretch")
    with n2:
        fig_box = px.box(
            df, x="True_Archetype", y=["E1_NonOriented", "E2_NonOriented"],
            title="Stage 1 (E1) vs. Stage 2 (E2) Efficiency Spread",
            labels={"value": "Efficiency Score", "variable": "Stage", "True_Archetype": "Synthetic Group"},
        )
        st.plotly_chart(fig_box, width="stretch")

    st.divider()
    st.subheader("Explainable AI (XAI): Regressor vs. Classifier Feature Importance")
    reg_imp = metrics["regressor_feature_importance"]
    cls_imp = metrics["classifier_feature_importance"]
    top_feat, top_val = max(reg_imp.items(), key=lambda kv: kv[1])

    x1, x2 = st.columns(2)
    with x1:
        reg_df = pd.DataFrame(reg_imp.items(), columns=["Feature", "Importance"]).sort_values("Importance")
        fig_reg = px.bar(reg_df, x="Importance", y="Feature", orientation="h", text_auto=".3f", title="Regressor Importance (Predicting E0 Efficiency)", color="Importance", color_continuous_scale="Greens")
        st.plotly_chart(fig_reg, width="stretch")
    with x2:
        cls_df = pd.DataFrame(cls_imp.items(), columns=["Feature", "Importance"]).sort_values("Importance")
        fig_cls = px.bar(cls_df, x="Importance", y="Feature", orientation="h", text_auto=".3f", title="Classifier Importance (Predicting Pattern Group)", color="Importance", color_continuous_scale="Blues")
        st.plotly_chart(fig_cls, width="stretch")

    st.info(
        f"**Computed takeaway:** For predicting SBM efficiency (`E0_NonOriented`), **`{top_feat}`** carries "
        f"**{top_val * 100:.1f}%** of Random Forest regressor importance — whereas classification weights "
        "spread across operational features."
    )

    st.subheader("Raw SBM Network Audit Table")
    st.dataframe(
        df[["Branch_ID", "True_Archetype", "E0_NonOriented", "E1_NonOriented", "E2_NonOriented", "Reduct_%_OpCost", "Expand_%_Revenue", "Mitigat_%_CarbonNPL"]],
        width="stretch",
        hide_index=True,
    )

# --- TAB 3: LIVE SCENARIO SIMULATOR (RF + MLP SIDE-BY-SIDE) ---
with tab3:
    st.subheader("Live Operational Scenario Simulator")
    st.caption("Both pre-trained surrogates (Random Forest & scikit-learn MLP) run side-by-side. Approximate — run the LP solver for exact SBM scores.")

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_x1 = st.slider("Op Cost ($M)", 0.5, 7.0, float(branch_data["x1_OpCost"]), 0.1)
        sim_x2 = st.slider("Staff Count (FTE)", 5, 60, int(round(branch_data["x2_Staff"])), 1)
    with s2:
        sim_z1 = st.slider("Green Deposits ($M)", 5.0, 40.0, float(branch_data["z1_GreenDeposits"]), 0.5)
        sim_z2 = st.slider("ESG Accounts", 100, 1200, int(round(branch_data["z2_ESGAccounts"])), 10)
    with s3:
        sim_y1 = st.slider("Green Revenue ($M)", 1.0, 10.0, float(branch_data["y1_GreenRevenue"]), 0.1)
        sim_y2 = st.slider("Carbon NPL ($M)", 0.05, 6.0, float(branch_data["y2_CarbonNPL"]), 0.05)

    in_df = pd.DataFrame([[sim_x1, sim_x2, sim_z1, sim_z2, sim_y1, sim_y2]], columns=FEATURE_COLS)
    pred_rf = float(np.clip(rf_reg.predict(in_df)[0], 0.0, 1.0)) * 100
    pred_mlp = float(np.clip(mlp_reg.predict(in_df)[0], 0.0, 1.0)) * 100
    pred_arch = str(rf_cls.predict(in_df)[0])

    p1, p2, p3 = st.columns(3)
    p1.metric("Random Forest Predicted E0", f"{pred_rf:.1f}%")
    p2.metric("MLP Predicted E0", f"{pred_mlp:.1f}%")
    p3.metric("Predicted Pattern Group", pred_arch)

# --- TAB 4: CUSTOM BANK HEALTH AUDIT (RESTORED EXECUTIVE REPORT + BENCHMARK TABLE!) ---
with tab4:
    st.subheader("Custom Bank & Branch Health Diagnostic Report")
    with st.form("custom_bank_form"):
        b_name = st.text_input("Branch / Institution Name", value="Custom Regional Branch")
        c_in1, c_in2, c_in3 = st.columns(3)
        with c_in1:
            c_x1 = st.number_input("Operational Cost ($M)", min_value=0.1, max_value=50.0, value=3.2, step=0.1)
            c_x2 = st.number_input("Staff Count (FTE)", min_value=1, max_value=500, value=25, step=1)
        with c_in2:
            c_z1 = st.number_input("Green Deposits ($M)", min_value=0.1, max_value=200.0, value=18.5, step=0.5)
            c_z2 = st.number_input("ESG Accounts Active", min_value=10, max_value=10000, value=450, step=10)
        with c_in3:
            c_y1 = st.number_input("Green Revenue ($M)", min_value=0.1, max_value=100.0, value=4.2, step=0.1)
            c_y2 = st.number_input("Carbon NPL ($M)", min_value=0.0, max_value=50.0, value=0.8, step=0.05)
        submit_btn = st.form_submit_button("Run Health Audit & Generate Executive Report", width="stretch")

    if submit_btn or st.session_state.get("custom_run", False):
        st.session_state["custom_run"] = True
        custom_df = pd.DataFrame([[c_x1, c_x2, c_z1, c_z2, c_y1, c_y2]], columns=FEATURE_COLS)
        pred_rf = float(np.clip(rf_reg.predict(custom_df)[0], 0.0, 1.0)) * 100
        pred_mlp = float(np.clip(mlp_reg.predict(custom_df)[0], 0.0, 1.0)) * 100
        pred_arch = str(rf_cls.predict(custom_df)[0])

        net_scores = df["E0_NonOriented"].to_numpy() * 100
        pct_rank = int(round((net_scores < pred_rf).mean() * 100))
        pct_label = _ordinal(pct_rank)
        tier = "High" if pred_rf >= 75 else ("Moderate" if pred_rf >= 55 else ("Below Avg" if pred_rf >= 40 else "Low"))

        st.divider()
        st.markdown(f"### Executive Health Report: **{b_name}**")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("RF Predicted E0", f"{pred_rf:.1f}%")
        h2.metric("MLP Predicted E0", f"{pred_mlp:.1f}%")
        h3.metric("Network Percentile (vs 300)", f"{pct_label} pct")
        h4.metric("Efficiency Tier", tier)

        st.markdown("#### Executive Diagnostic & Action Plan")
        if pred_rf >= 99.0:
            st.success(f"**{b_name}** scores near the efficient frontier (**{pred_rf:.1f}%** RF / **{pred_mlp:.1f}%** MLP). Document workflows as a peer benchmark.")
        elif pred_arch == "Stage 1 Bottleneck":
            st.warning(
                f"**{b_name}** shows a **Stage 1 front-office pattern** (RF **{pred_rf:.1f}%**, MLP **{pred_mlp:.1f}%**, {pct_label} percentile).\n"
                f"- Review OpCost (**${c_x1:.2f}M**) and staffing (**{c_x2} FTEs**) relative to green deposits (**${c_z1:.2f}M**).\n"
                "- Streamline onboarding and reallocate administrative overhead toward ESG account conversion."
            )
        elif pred_arch == "Stage 2 Bottleneck":
            st.error(
                f"**{b_name}** shows a **Stage 2 revenue/risk pattern** (RF **{pred_rf:.1f}%**, MLP **{pred_mlp:.1f}%**, {pct_label} percentile).\n"
                f"- Prioritise Carbon NPL mitigation (**${c_y2:.2f}M**) relative to green revenue (**${c_y1:.2f}M**).\n"
                "- Tighten underwriting for carbon-intensive borrowers and expand higher-yield green lending."
            )
        else:
            st.info(
                f"**{b_name}** resembles the synthetic `'Efficient-Profile'` group, yet its predicted efficiency is "
                f"**{pred_rf:.1f}%** (RF) / **{pred_mlp:.1f}%** (MLP), {pct_label} percentile. "
                "Compare each input/output below against the network average — run the LP solver for exact slacks."
            )

        st.markdown("#### Metric Comparison Against 300-Branch Network Average")
        bench_df = pd.DataFrame({
            "Operational Metric": ["Op Cost ($M)", "Staff Count (FTE)", "Green Deposits ($M)", "ESG Accounts", "Green Revenue ($M)", "Carbon NPL ($M)"],
            f"Your Branch ({b_name})": [f"${c_x1:.2f}M", f"{c_x2}", f"${c_z1:.2f}M", f"{c_z2}", f"${c_y1:.2f}M", f"${c_y2:.2f}M"],
            "Network Average (300)": [
                f"${df['x1_OpCost'].mean():.2f}M",
                f"{df['x2_Staff'].mean():.1f}",
                f"${df['z1_GreenDeposits'].mean():.2f}M",
                f"{df['z2_ESGAccounts'].mean():.0f}",
                f"${df['y1_GreenRevenue'].mean():.2f}M",
                f"${df['y2_CarbonNPL'].mean():.2f}M",
            ],
        })
        st.dataframe(bench_df, width="stretch", hide_index=True)
