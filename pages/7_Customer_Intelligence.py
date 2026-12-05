"""Customer intelligence: aggregate profiles and local trusted model inference."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Intelligence",layout="wide")
st.title("Customer Intelligence")
st.caption("UCI Online Retail | Log-RFM K-means | Separate from fraud prediction")
root=Path(__file__).resolve().parents[1]/"artifacts"
if not (root/"customer_segmentation.joblib").is_file() or not (root/"customer_profiles.json").is_file():
    st.warning("Train the local segmentation model using the README instructions first.")
    st.stop()
report=json.loads((root/"customer_profiles.json").read_text())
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
    model=joblib.load(root/"customer_segmentation.joblib")
    result=int(model.predict(pd.DataFrame([[recency,frequency,monetary]],columns=report["features"]))[0])
    st.success(f"Assigned segment: {result}")
    st.caption("Exploratory customer segmentation, not a fraud risk score.")
