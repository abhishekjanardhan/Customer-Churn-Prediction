# ==========================================
# Customer Churn Prediction using Random Forest
# ==========================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Shape:", df.shape)

# ==========================================
# Data Cleaning
# ==========================================

if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# ==========================================
# Encode All Categorical Columns
# ==========================================

print("\nCategorical Columns Before Encoding:")
print(df.select_dtypes(include=["object"]).columns)

for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

print("\nCategorical Columns After Encoding:")
print(df.select_dtypes(include=["object"]).columns)

# ==========================================
# Features and Target
# ==========================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==========================================
# Debug Check
# ==========================================

print("\n===== DATA TYPES =====")
print(X_train.dtypes)

print("\n===== OBJECT COLUMNS =====")
print(X_train.select_dtypes(include=["object"]).columns)

# ==========================================
# Random Forest Model
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# ==========================================
# Train Model
# ==========================================

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== RESULTS ==========")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, y_pred))

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))

# ==========================================
# Save Model
# ==========================================

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)
print("\nModel saved successfully as model.pkl")