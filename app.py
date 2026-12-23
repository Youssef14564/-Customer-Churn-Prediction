from __future__ import annotations

import streamlit as st

from model.predict import inference, load_artifacts
from model.preprocess import VALID_AREA_CODES


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered",
)


@st.cache_resource
def check_model():
    """Load the trained model once and keep it cached."""
    return load_artifacts()


st.title("Telecom Customer Churn Prediction")
st.write("Enter the customer's information to predict whether they are likely to leave the service.")

try:
    check_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


with st.form("customer_input_form"):
    st.subheader("Customer information")

    col1, col2 = st.columns(2)

    with col1:
        account_length = st.number_input(
            "Account length (months)", min_value=1, max_value=300, value=100
        )
        area_code = st.selectbox("Area code", VALID_AREA_CODES, index=1)
        international_plan = st.selectbox("International plan", ["No", "Yes"])
        voice_mail_plan = st.selectbox("Voice mail plan", ["No", "Yes"])
        voice_mail_messages = st.number_input(
            "Number of voice mail messages", min_value=0, max_value=60, value=0
        )
        customer_service_calls = st.number_input(
            "Customer service calls", min_value=0, max_value=10, value=1
        )

    with col2:
        day_minutes = st.number_input(
            "Total day minutes", min_value=0.0, max_value=450.0, value=160.0
        )
        day_calls = st.number_input(
            "Total day calls", min_value=0, max_value=220, value=100
        )
        evening_minutes = st.number_input(
            "Total evening minutes", min_value=0.0, max_value=450.0, value=200.0
        )
        evening_calls = st.number_input(
            "Total evening calls", min_value=0, max_value=220, value=100
        )
        night_minutes = st.number_input(
            "Total night minutes", min_value=0.0, max_value=450.0, value=200.0
        )
        night_calls = st.number_input(
            "Total night calls", min_value=0, max_value=220, value=100
        )
        international_minutes = st.number_input(
            "Total international minutes", min_value=0.0, max_value=40.0, value=10.0
        )
        international_calls = st.number_input(
            "Total international calls", min_value=0, max_value=30, value=4
        )

    submitted = st.form_submit_button(
        "Predict customer churn", type="primary", use_container_width=True
    )


if submitted:
    customer_data = {
        "Account length": int(account_length),
        "Area code": str(area_code),
        "International plan": international_plan,
        "Voice mail plan": voice_mail_plan,
        "Number vmail messages": int(voice_mail_messages),
        "Total day minutes": float(day_minutes),
        "Total day calls": int(day_calls),
        "Total eve minutes": float(evening_minutes),
        "Total eve calls": int(evening_calls),
        "Total night minutes": float(night_minutes),
        "Total night calls": int(night_calls),
        "Total intl minutes": float(international_minutes),
        "Total intl calls": int(international_calls),
        "Customer service calls": int(customer_service_calls),
    }

    try:
        result = inference(customer_data)

        st.subheader("Prediction result")

        if result["churn"]:
            st.error("Prediction: Customer is likely to churn.")
        else:
            st.success("Prediction: Customer is likely to stay.")

        probability_col, confidence_col = st.columns(2)
        probability_col.metric(
            "Churn probability", f"{result['churn_probability']:.1%}"
        )
        confidence_col.metric("Prediction confidence", f"{result['confidence']:.1%}")

        st.write(f"**Risk level:** {result['risk_tier']}")

        if result["risk_factors"]:
            st.write("**Factors that may increase churn risk:**")
            for factor in result["risk_factors"]:
                st.write(f"- {factor}")

        if result["protective_factors"]:
            st.write("**Factors that may reduce churn risk:**")
            for factor in result["protective_factors"]:
                st.write(f"- {factor}")

    except (ValueError, TypeError, KeyError) as error:
        st.error(f"Could not generate a prediction: {error}")
    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")
