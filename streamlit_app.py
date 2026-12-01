import streamlit as st
import requests

# FastAPI address
API_URL = "http://127.0.0.1:8001"

# Configure the Streamlit page
st.set_page_config(
    page_title="Customer Churn Prediction", page_icon="🏦", layout="centered"
)

# Page title and description
st.title("🏦 Customer Churn Prediction")
st.write(
    "Enter customer information to predict whether "
    "the customer is likely to leave the bank."
)

# Check API status in the sidebar
st.sidebar.title("API Status")

try:
    health_response = requests.get(f"{API_URL}/docs", timeout=3)

    if health_response.status_code == 200:
        st.sidebar.success("API is online")
    else:
        st.sidebar.error("API is not responding correctly")

except requests.exceptions.RequestException:
    st.sidebar.error("API is offline or unreachable")

# Customer information form
with st.form("customer_form"):

    st.subheader("Customer Information")

    credit_score = st.number_input(
        "Credit Score", min_value=350, max_value=850, value=650
    )

    gender = st.selectbox("Gender", ["Female", "Male"])

    age = st.number_input("Age", min_value=18, max_value=100, value=40)

    tenure = st.number_input(
        "Tenure (years)",
        min_value=0,
        max_value=10,
        value=5,
    )

    balance = st.number_input(
        "Account Balance", min_value=0.0, max_value=250000.0, value=100000.0
    )

    num_products = st.number_input(
        "Number of Products", min_value=1, max_value=4, value=2
    )

    has_cr_card = st.selectbox(
        "Has Credit Card?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    is_active_member = st.selectbox(
        "Is Active Member?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    estimated_salary = st.number_input(
        "Estimated Salary", min_value=0.0, max_value=200000.0, value=80000.0
    )

    submitted = st.form_submit_button("Predict Customer Churn")

# Send data to FastAPI when the user clicks the button
if submitted:

    customer_data = {
        "CreditScore": int(credit_score),
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": float(estimated_salary),
    }

    try:
        with st.spinner("Predicting customer churn..."):

            response = requests.post(
                f"{API_URL}/predict", json=customer_data, timeout=10
            )

        if response.status_code == 200:

            result = response.json()
            prediction = result["prediction"]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("Customer will leave the bank")
            else:
                st.success("Customer will stay with the bank")

            st.metric(label="Prediction", value=prediction)

        elif response.status_code == 422:
            st.error("Invalid customer data. Please review your input.")

        elif response.status_code == 500:
            st.error("Internal server error. The API encountered a problem.")

        else:
            st.error(f"API error: HTTP {response.status_code}")

    except requests.exceptions.Timeout:
        st.error("The API took too long to respond.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API. " "Make sure FastAPI is running.")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")
