import streamlit as st
import pandas as pd
import joblib

model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('expected_columns.pkl')

st.title("Telco Customer Churn Predictor 📊")
st.write("Enter the customer's details below to predict if they are likely to churn.")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=120.0, value=50.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=500.0)

with col2:
    contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
    internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
    payment_method = st.selectbox("Payment Method", ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])

if st.button("Predict Churn Risk"):
    
    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Contract': [contract],
        'InternetService': [internet_service],
        'PaymentMethod': [payment_method]
    })
    

    input_encoded = pd.get_dummies(input_data)
    
    
    input_aligned = input_encoded.reindex(columns=expected_columns, fill_value=0)
    
    
    input_aligned[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(input_aligned[['tenure', 'MonthlyCharges', 'TotalCharges']])
    
    
    prediction = model.predict(input_aligned)[0]
    probability = model.predict_proba(input_aligned)[0][1]
    
    
    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ High Risk of Churn! (Probability: {probability:.0%})")
    else:
        st.success(f"✅ Customer is likely to stay. (Churn Probability: {probability:.0%})")
