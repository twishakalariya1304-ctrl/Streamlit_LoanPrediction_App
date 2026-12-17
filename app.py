
import streamlit as st
import pandas as pd
import joblib

# Load trained pipeline
model = joblib.load("loan_pipeline.pkl")

# Page configuration
st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #17365D;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🏦 Loan Prediction System")
st.write("Check your loan approval eligibility using Machine Learning.")
st.divider()

st.subheader("Applicant Information")

# Input form
with st.form("loan_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Marital Status", ["Yes", "No"])
        dependents = st.selectbox(
            "Number of Dependents",
            ["0", "1", "2", "3+"]
        )
        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )
        self_employed = st.selectbox(
            "Self Employed",
            ["Yes", "No"]
        )

        applicant_income = st.number_input(
            "Applicant Income (Monthly)",
            min_value=0,
            value=5000
        )

    with col2:
        coapplicant_income = st.number_input(
            "Coapplicant Income (Monthly)",
            min_value=0,
            value=0
        )
        loan_amount = st.number_input(
            "Loan Amount (in thousands)",
            min_value=0,
            value=150
        )
        loan_term = st.selectbox(
            "Loan Term (Days)",
            [120, 180, 240, 300, 360, 480]
        )
        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x: "Good (1)" if x == 1.0 else "Bad (0)"
        )
        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    submit = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)[0]
    st.write("Raw Prediction:", prediction)

    st.write("Prediction Probabilities:")
    st.write(model.predict_proba(input_data))  

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Congratulations! Loan is likely to be APPROVED.")
    else:
        st.error("❌ Loan is likely to be NOT APPROVED.")

    # Prediction probability
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        confidence = max(probabilities) * 100

        st.metric("Model Confidence", f"{confidence:.2f}%")

    st.caption(
        "Note: This is an ML-based estimate, not an actual bank decision."
    )
