"""Customer intelligence: aggregate profiles and local trusted model inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from src.styles import inject_global_css, footer

st.set_page_config(page_title="Customer Intelligence | FraudShield",layout="wide")
inject_global_css()
st.title("Customer Intelligence")
st.caption("UCI Online Retail | Log-RFM K-means | Separate from fraud prediction")
root=Path(__file__).resolve().parents[1]/"fraud_ml"
report=json.loads((root/"customer_model.json").read_text())
profiles=pd.DataFrame(report["profiles"])
st.caption("Training cutoff: "+report["cutoff"])
st.dataframe(profiles,hide_index=True)
st.bar_chart(profiles.set_index("cluster")["customers"])
st.subheader("Predict a customer segment")
with st.form("rfm"):
    recency=st.number_input("Days since last purchase",min_value=0.0,value=30.0)
    frequency=st.number_input("Number of orders",min_value=1,value=3)
    monetary=st.number_input("Total spend (GBP)",min_value=0.01,value=500.0)
    submitted=st.form_submit_button("Predict segment")
if submitted:
    z=(np.log1p([recency,frequency,monetary])-np.array(report["mean"]))/np.array(report["scale"])
    result=int(np.argmin(np.sum((np.array(report["centers"])-z)**2,axis=1)))
    st.success(f"Assigned segment: {result}")
    st.caption("Exploratory customer segmentation, not a fraud risk score.")

footer()
