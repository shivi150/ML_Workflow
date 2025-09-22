import streamlit as st
import pandas as pd
from src.predict import predict

st.title("Customer Churn Prediction")

uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])

if uploaded_file:
    input_df = pd.read_csv(uploaded_file)
    predictions = predict(input_df)
    input_df['Prediction'] = predictions
    st.write(input_df)
