import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

raw_features = ["Age", "Gender", "Condition", "Satisfaction"]

# One-hot encode Gender and Condition so categories have no fake numeric order
X = pd.get_dummies(df[raw_features], columns=["Gender", "Condition"], dtype=int)
y = (df["Readmission"] == "Yes").astype(int)

feature_cols = list(X.columns)
gender_options = sorted(df["Gender"].unique().tolist())
condition_options = sorted(df["Condition"].unique().tolist())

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
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Models that need scaled inputs
scaled_models = {"SVM", "Linear Regression", "KNN"}

# --------------------------------
# 5. Train & Evaluate All 6 Models
# --------------------------------

results = []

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

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
    })

results_df = (
    pd.DataFrame(results)
    .sort_values(by=["F1-Score", "Accuracy"], ascending=False)
    .reset_index(drop=True)
)

best_model_name = results_df.loc[0, "Model"]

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
    "feature_cols": feature_cols,
    "gender_options": gender_options,
    "condition_options": condition_options,
    "results_df": results_df,
    "best_model_name": best_model_name,
}

with open("models.pkl", "wb") as file:
    pickle.dump(bundle, file)

print("\nSaved trained models and results to models.pkl")
