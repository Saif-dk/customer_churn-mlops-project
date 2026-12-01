from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
import pandas as pd
import joblib


# Initialize the FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting whether a bank customer will leave.",
    version="1.0.0"
)


# Load the trained model and scaler
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")


# Define the structure of the input data
class CustomerData(BaseModel):
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerData):

    # Convert the received data into a dictionary
    data = customer.model_dump()

    # Encode Gender using the same encoding as during training
    data["Gender"] = 0 if data["Gender"] == "Female" else 1

    # Create a DataFrame with the exact training feature order
    input_data = pd.DataFrame([data], columns=[
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ])

    # Apply the saved scaler
    scaled_data = scaler.transform(input_data)

    # Make the prediction
    prediction = model.predict(scaled_data)[0]

    # Return the result
    return {
        "prediction": int(prediction),
        "result": "Customer will leave" if prediction == 1 else "Customer will stay"
    }
