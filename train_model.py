import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# 1. Load data and preprocess
df = pd.read_csv('data/Telco-Customer-Churn.csv')
df.drop('customerID', axis=1, inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 2. Separate features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# 3. One-Hot Encode categorical variables and save the expected column names
X = pd.get_dummies(X, drop_first=True)
expected_columns = X.columns # Save these for the web app

# 4. Train-Test Split & Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.fit_transform(X_train[['tenure', 'MonthlyCharges', 'TotalCharges']])

# 5. Handle imbalance and Train
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train_smote, y_train_smote)

# 6. Save the model, scaler, and column names to disk
joblib.dump(model, 'churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(expected_columns, 'expected_columns.pkl')
print("Model saved successfully!")