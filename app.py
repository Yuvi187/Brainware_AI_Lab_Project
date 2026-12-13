"""Streamlit dashboard for the churn EDA. Run: streamlit run app.py"""
import streamlit as st

from models.lab_model import run_pipeline

out = run_pipeline()
eda = out["eda"]
st.title("Customer Churn EDA")
a, b = st.columns(2)
a.metric("Customers", len(eda.df))
b.metric("Churn rate", f"{eda.churn_rate():.2f}%")
column = st.selectbox("Compare churn rate by",
                      ["Contract", "TenureBand", "InternetService", "PaymentMethod",
                       "TechSupport", "OnlineSecurity", "SeniorCitizen", "gender"])
table = eda.churn_by(column)
st.bar_chart(table["churn_rate_%"])
st.dataframe(table)
st.subheader("Baseline classifier (test set)")
st.json({k: round(v, 4) for k, v in out["test"].items()})
