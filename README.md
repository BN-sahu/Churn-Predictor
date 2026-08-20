# 📊 Telco Customer Churn Prediction App

**Live Application:** [Click here to view the live app!](https://bn-sahu-churn-predictor.streamlit.app/)

## 🚀 Project Overview
Customer retention is a critical metric for subscription-based businesses. This project is an end-to-end Machine Learning web application that predicts the likelihood of a customer churning (canceling their service) based on their account information, demographics, and service subscriptions. 

By identifying at-risk customers, businesses can proactively offer targeted retention incentives.

## 🗄️ Dataset
The model was trained on the widely used **Telco Customer Churn Dataset**.
*   **Total Records:** 7,032 customers
*   **Features:** 21 variables including tenure, monthly charges, contract type, and internet service.
*   **Target:** `Churn` (Yes/No)

## 🛠️ Tech Stack
*   **Language:** Python
*   **Data Processing & Analysis:** Pandas, NumPy
*   **Machine Learning:** Scikit-Learn (Random Forest Classifier)
*   **Imbalanced Data Handling:** SMOTE (Synthetic Minority Over-sampling Technique)
*   **Web Framework & Deployment:** Streamlit, Streamlit Community Cloud

## 🧠 Model Building & Performance
Due to the natural class imbalance in churn datasets (more customers stay than leave), accuracy is not a reliable metric. The dataset was balanced using **SMOTE** before training. 
*   **Algorithm:** Random Forest Classifier
*   **Data Scaling:** StandardScaler was applied to numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`).
*   **Categorical Encoding:** One-Hot Encoding via Pandas `get_dummies`.

