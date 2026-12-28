import pickle
import pandas as pd
import streamlit as st

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Hospital Readmission Prediction System",
    page_icon="🏥",
    layout="wide"
)

# --------------------------------
# 2. Student Details (Top Bar)
# --------------------------------

st.markdown(
    "**Name:** K.DHIRAJ VARMA &nbsp;&nbsp;&nbsp; "
    "**RollNo:** AM.SC.U4AID24056 &nbsp;&nbsp;&nbsp; "
    "**Mail:** am.sc.u4aid24056@am.students.amrita.edu"
)
st.divider()

# --------------------------------
# 3. Application Heading
# --------------------------------

st.title("🏥 Hospital Readmission Prediction System")

st.write(
    "A machine learning application for hospital readmission prediction "
    "using Naive Bayes, SVM, Linear Regression, Random Forest, Decision Tree, "
    "and KNN. This application was created as part of the Introduction to "
    "Biomedical Informatics course at the School of Computing, Amrita Vishwa "
    "Vidyapeetham, Amritapuri Campus. The application is intended for "
    "educational purposes only and should not be used for medical diagnosis "
    "or treatment."
)

st.info("Enter the required patient attributes to generate a prediction.")

# --------------------------------
# 4. Load Trained Models
# --------------------------------

@st.cache_resource
def load_models():
    with open("models.pkl", "rb") as file:
        return pickle.load(file)


bundle = load_models()

models = bundle["models"]
scaled_models = bundle["scaled_models"]
scaler = bundle["scaler"]
feature_cols = bundle["feature_cols"]
gender_options = bundle["gender_options"]
condition_options = bundle["condition_options"]
results_df = bundle["results_df"]
best_model_name = bundle["best_model_name"]

# --------------------------------
# 5. Model Comparison Table
# --------------------------------

st.subheader("Model Comparison Results")

display_df = results_df.copy()
for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
    display_df[col] = (display_df[col] * 100).round(2).astype(str) + "%"

st.dataframe(display_df, hide_index=True, width="stretch")

best_row = results_df.iloc[0]
st.success(
    f"Best Model: **{best_model_name}** "
    f"(Accuracy: {best_row['Accuracy']*100:.2f}%, "
    f"Precision: {best_row['Precision']*100:.2f}%, "
    f"Recall: {best_row['Recall']*100:.2f}%, "
    f"F1-Score: {best_row['F1-Score']*100:.2f}%)"
)

# --------------------------------
# 6. User Input Section
# --------------------------------

st.subheader("Enter Patient Attributes")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=55,
        step=1
    )

    gender = st.selectbox(
        "Gender",
        gender_options
    )

with col2:
    condition = st.selectbox(
        "Condition",
        condition_options
    )

    satisfaction = st.number_input(
        "Satisfaction (1 to 5)",
        min_value=1,
        max_value=5,
        value=3,
        step=1
    )

# --------------------------------
# 7. Prediction (Using Best Model)
# --------------------------------

if st.button("Predict Readmission", type="primary"):
    # Create a one-hot encoded input row matching training columns
    input_data = pd.DataFrame(0, index=[0], columns=feature_cols)
    input_data["Age"] = age
    input_data["Satisfaction"] = satisfaction
    input_data[f"Gender_{gender}"] = 1
    input_data[f"Condition_{condition}"] = 1

    model = models[best_model_name]

    if best_model_name in scaled_models:
        model_input = scaler.transform(input_data)
    else:
        model_input = input_data

    if best_model_name == "Linear Regression":
        prediction = int(model.predict(model_input)[0] >= 0.5)
    else:
        prediction = int(model.predict(model_input)[0])

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"Prediction: Readmission Likely (using {best_model_name})")
        st.write(
            f"The best model ({best_model_name}) predicts class 1 (Readmission: Yes)."
        )
    else:
        st.success(f"Prediction: No Readmission (using {best_model_name})")
        st.write(
            f"The best model ({best_model_name}) predicts class 0 (Readmission: No)."
        )

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[0]

        st.write("### Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Class": ["No Readmission", "Readmission"],
            "Probability (%)": (probabilities * 100).round(2)
        })

        st.dataframe(
            probability_df,
            hide_index=True,
            width="stretch"
        )

        st.write(
            f"Estimated probability of readmission: "
            f"**{probabilities[1] * 100:.2f}%**"
        )

# --------------------------------
# 8. Footer
# --------------------------------

st.divider()

st.caption(
    "Educational machine learning demonstration. "
    "This application is not a medical diagnostic tool."
)
