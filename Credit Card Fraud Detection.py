# =====================================================
# Project 3: Credit Card Fraud Detection (Fixed Version)
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, classification_report
)
from imblearn.over_sampling import SMOTE

# =====================================================
# Step 1: Load Dataset
# =====================================================
df = pd.read_csv("creditcard.csv")
print("✅ Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())

# =====================================================
# Step 2: Handle Missing or Invalid Values
# =====================================================
print("\n🔍 Checking for missing values:")
print(df.isnull().sum())

# Drop rows with missing target values
df = df.dropna(subset=["Class"])

# Replace any remaining NaNs with 0
df = df.fillna(0)

print("\n✅ Missing values handled.")
print(df["Class"].value_counts())

# =====================================================
# Step 3: Scale Amount & Time
# =====================================================
scaler = StandardScaler()
df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
df["scaled_time"] = scaler.fit_transform(df[["Time"]])
df = df.drop(["Time", "Amount"], axis=1)

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# =====================================================
# Step 4: Handle Class Imbalance with SMOTE
# =====================================================
print("\nBefore SMOTE:\n", y.value_counts())

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("\nAfter SMOTE:\n", y_resampled.value_counts())

# =====================================================
# Step 5: Train-Test Split
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# =====================================================
# Step 6: Train Models
# =====================================================
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)

# =====================================================
# Step 7: Evaluation Function
# =====================================================
def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print(f"\n📊 {name} Results:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")
    print("Precision:", round(precision_score(y_test, y_pred)*100, 2), "%")
    print("Recall:", round(recall_score(y_test, y_pred)*100, 2), "%")
    print("F1-Score:", round(f1_score(y_test, y_pred)*100, 2), "%")
    print("ROC-AUC:", round(roc_auc_score(y_test, y_pred)*100, 2), "%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# =====================================================
# Step 8: Evaluate All Models
# =====================================================
evaluate(lr, X_test, y_test, "Logistic Regression")
evaluate(rf, X_test, y_test, "Random Forest")
evaluate(xgb, X_test, y_test, "XGBoost")

# =====================================================
# Step 9: Predict Custom Transaction
# =====================================================
sample = X_test.iloc[:1]
pred = xgb.predict(sample)
print("\n💳 Custom Transaction Prediction:", "Fraud" if pred[0] == 1 else "Legit")
