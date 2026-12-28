import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------
# 1. Load Dataset
# --------------------------------

df = pd.read_csv("hospital-data-analysis.csv")

# --------------------------------
# 2. Feature Selection & Encoding
# --------------------------------
# From the EDA notebook:
# - Patient_ID is only an identifier
# - Length_of_Stay grows with Patient_ID (data-generation artifact)
# - Procedure, Cost, and Outcome are fixed 1-to-1 with Condition
# Target column: Readmission (No = 0, Yes = 1)

feature_cols = ["Age", "Gender", "Condition", "Satisfaction"]

X = df[feature_cols].copy()
y = (df["Readmission"] == "Yes").astype(int)

# Encode text columns into numbers
encoders = {}
for col in ["Gender", "Condition"]:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# --------------------------------
# 3. Train-Test Split (80% / 20%)
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features for distance / margin / linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------
# 4. Define the 6 Models
# --------------------------------

models = {
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(random_state=42),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Models that need scaled inputs
scaled_models = {"SVM", "Linear Regression", "KNN"}

# --------------------------------
# 5. Train & Evaluate All 6 Models
# --------------------------------

results = []
confusion_matrices = {}

for name, model in models.items():
    if name in scaled_models:
        model.fit(X_train_scaled, y_train)
        raw_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        raw_pred = model.predict(X_test)

    # Linear Regression outputs continuous numbers, so convert to 0/1 at 0.5
    if name == "Linear Regression":
        y_pred = (raw_pred >= 0.5).astype(int)
    else:
        y_pred = raw_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
    })

    confusion_matrices[name] = confusion_matrix(y_test, y_pred)

results_df = (
    pd.DataFrame(results)
    .sort_values(by=["F1-Score", "Accuracy"], ascending=False)
    .reset_index(drop=True)
)

best_model_name = results_df.loc[0, "Model"]

# Print summary in terminal
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))
print(f"\nSuggested Best Model: {best_model_name}")

# --------------------------------
# 6. Save Models & Metadata
# --------------------------------

bundle = {
    "models": models,
    "scaled_models": scaled_models,
    "scaler": scaler,
    "encoders": encoders,
    "feature_cols": feature_cols,
    "results_df": results_df,
    "confusion_matrices": confusion_matrices,
    "best_model_name": best_model_name,
    "train_size": len(X_train),
    "test_size": len(X_test),
}

with open("models.pkl", "wb") as file:
    pickle.dump(bundle, file)

print("\nSaved trained models and results to models.pkl")
