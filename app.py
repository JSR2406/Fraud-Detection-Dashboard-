"""FraudShield analytics workbench — exploratory fraud detection research."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from fraud_ml.config import settings
from src.data_loader import load_data, get_class_distribution, dataset_source_label, is_demo_source
from src.visualizations import class_distribution_pie, transaction_amount_hist, hourly_fraud_rate, correlation_heatmap
from src.styles import inject_global_css, render_brand, section_title, footer

st.set_page_config(page_title="FraudShield | Risk intelligence workbench", page_icon="assets/fraudshield.svg", layout="wide", initial_sidebar_state="expanded")
inject_global_css()

SOURCE_LABEL = dataset_source_label()
demo = is_demo_source(SOURCE_LABEL)

with st.sidebar:
    render_brand()
    st.caption("ANALYST WORKSPACE")
    st.markdown("Explore the dataset, evaluate models, and inspect scoring evidence. No transactions are approved or blocked by this app.")
    st.divider()
    st.caption("CONFIGURED ARTIFACT")
    if Path(settings.artifact_path).is_file():
        st.info("Artifact file detected. Validity is checked when scoring.")
    else:
        st.warning("No persisted artifact configured. Scoring will require a trusted model.")
    st.caption(f"Dataset mode: {SOURCE_LABEL}")
    st.caption("Built by Janmejay Singh Rathore")

st.markdown("""
<div class="risk-kicker"><span>RISK INTELLIGENCE // WORKBENCH</span><span>Research edition</span></div>
<div class="risk-hero">
    <div><p class="risk-eyebrow">01 · TRANSACTION EVIDENCE</p>
        <h1>Make risk<br><em>visible.</em></h1>
        <p>Investigate labeled transactions, examine distribution shifts, and review advisory scores with their model provenance.</p>
    </div>
    <div class="risk-figure" aria-hidden="true"><svg width="220" height="124" viewBox="0 0 220 124" fill="none">
      <path d="M0 25H220M0 50H220M0 75H220M0 100H220M44 0V124M88 0V124M132 0V124M176 0V124" stroke="#52717b" stroke-dasharray="3 5"/>
      <circle cx="110" cy="62" r="49" stroke="#7c9ba2" stroke-width="1.5"/><circle cx="110" cy="62" r="36" stroke="#7c9ba2" stroke-width="1.5" stroke-dasharray="3 6"/>
      <path d="M70 63 88 63 101 38 113 87 124 57 151 57" stroke="#e7b777" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><circle cx="151" cy="57" r="4" fill="#e7b777"/>
    </svg><span>Illustrative signal · no live feed</span></div>
</div>
""", unsafe_allow_html=True)

if demo:
    st.warning("DEMO / SYNTHETIC DATA IN USE — All figures and advisory scores are exploratory, not validated real-world results. Use real mode only with appropriately licensed, authorized data.")
else:
    st.info("Real-data mode configured · Dataset labels and model evaluations are historical evidence, not confirmation of fraud or production validity.")

try:
    df = load_data()
except RuntimeError:
    st.error("The configured dataset could not be loaded. No synthetic fallback was applied. Ask the operator to verify the data source and configuration.")
    st.stop()
if df.empty:
    st.info("The configured dataset contains no records. Load a valid dataset to explore its distribution.")
    st.stop()

# Preserve the original operations and route to existing functional pages.
a, b, c = st.columns(3)
a.page_link("pages/1_📊_EDA.py", label="01 · Explore dataset →", icon="📊")
b.page_link("pages/3_🔮_Predict.py", label="02 · Inspect a score →", icon="🔎")
c.page_link("pages/6_📦_Batch_Detection.py", label="03 · Batch review →", icon="📁")

section_title("Dataset snapshot")
dist = get_class_distribution(df)
total = dist["Legitimate"] + dist["Fraud"]
fraud_rate = dist["Fraud"] / max(total, 1) * 100
avg_amt = df["TransactionAmt"].mean()
median_fraud = df.loc[df["isFraud"].eq(1), "TransactionAmt"].median() if dist["Fraud"] else None
night_fraud = None
if "TransactionDT" in df:
    hour = (df["TransactionDT"] // 3600) % 24
    night_tx = df[hour.lt(6) | hour.ge(22)]
    if len(night_tx):
        night_fraud = night_tx["isFraud"].mean() * 100

def fmt_pct(value):
    return f"{value:.1f}%" if pd.notna(value) else "—"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Labeled transactions", f"{total:,}")
m2.metric("Fraud-labeled share", f"{fraud_rate:.2f}%")
m3.metric("Average amount", f"${avg_amt:,.2f}")
m4.metric("Night fraud-labeled share", fmt_pct(night_fraud), help="Share of labeled records from 22:00–06:00 in dataset time")
st.caption(f"Source: {SOURCE_LABEL}. Labels are the dataset's annotations, not confirmed active incidents.")

section_title("Distribution and exposure")
left, right = st.columns([1, 1.35])
with left:
    st.plotly_chart(class_distribution_pie(dist), use_container_width=True)
with right:
    st.plotly_chart(transaction_amount_hist(df), use_container_width=True)
left, right = st.columns(2)
with left:
    if "TransactionDT" in df:
        st.plotly_chart(hourly_fraud_rate(df), use_container_width=True)
    else:
        st.info("No TransactionDT column is available for hourly analysis.")
with right:
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)

section_title("Segment evidence")
st.caption("Review group sample sizes alongside the observed fraction of fraud-labeled transactions; small groups can be unstable.")
left, right = st.columns(2)
for col, field, title in [(left, "card4", "Card types"), (right, "DeviceType", "Device groups")]:
    with col:
        st.subheader(title)
        if field in df.columns:
            summary = df.groupby(field, dropna=False)["isFraud"].agg(["size","mean"]).reset_index()
            summary["Fraud-labeled share"] = summary["mean"].mul(100)
            summary.rename(columns={field:"Segment","size":"Labeled records"}, inplace=True)
            st.dataframe(summary[["Segment","Labeled records","Fraud-labeled share"]].sort_values("Labeled records", ascending=False), hide_index=True, use_container_width=True, column_config={"Fraud-labeled share": st.column_config.NumberColumn(format="%.1f%%")})
        else:
            st.caption("This segment field is unavailable in the configured dataset.")
high_risk_pct = df.loc[df["TransactionAmt"].gt(500), "isFraud"].mean() * 100
low_risk_pct = df.loc[df["TransactionAmt"].le(100), "isFraud"].mean() * 100
st.markdown("**Transaction amount bands**")
band1, band2, band3 = st.columns(3)
band1.metric("Over $500 · fraud-labeled share", fmt_pct(high_risk_pct))
band2.metric("Up to $100 · fraud-labeled share", fmt_pct(low_risk_pct))
band3.metric("Median fraud-labeled amount", f"${median_fraud:,.2f}" if pd.notna(median_fraud) else "—")

section_title("Inspect records")
with st.expander("Show dataset sample"):
    n_rows = st.slider("Rows to display", 5, 100, 20)
    show_fraud_only = st.checkbox("Fraud-labeled records only")
    sample = df[df["isFraud"].eq(1)] if show_fraud_only else df
    # Real data rows are not exposed without authentication; retain non-sensitive
    # model-independent summary columns rather than show identifiers.
    if demo:
        st.dataframe(sample.head(n_rows), use_container_width=True)
    else:
        public_fields = [field for field in ("TransactionAmt","ProductCD","card4","DeviceType","isFraud") if field in sample.columns]
        st.dataframe(sample[public_fields].head(n_rows), use_container_width=True)
    st.caption(f"Displayed source: {SOURCE_LABEL}; no live transaction stream.")

section_title("Session scoring history")
recent = st.session_state.get("recent_predictions", [])
if not recent:
    st.info("No advisory scores in this session. Inspect a transaction on the Predict page or score a batch with a configured trusted model.")
else:
    recent_cols = ["Time", "Transaction", "Model Score", "Risk", "Decision", "Model Version", "Source"]
    recent_df = pd.DataFrame(recent).tail(5)[::-1]
    for col in recent_cols:
        if col not in recent_df.columns:
            recent_df[col] = "—"
    st.dataframe(recent_df[recent_cols], use_container_width=True, hide_index=True)
    st.caption("Only non-sensitive scoring metadata is retained in session state. Scores are advisory, not authorization decisions.")

footer()
