from fastapi import FastAPI  # importing the fastAPI frame work
from pydantic import BaseModel
import joblib  # import joblib library to load the model
import pandas as pd

app = FastAPI()  # creating the web application
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")  # load the scaler object from the file


# define transaction schema
class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/")  # this function would run when the homepage (/) is being visited
def home():
    return {"message": "Welcome to the Fraud Detection API"}  # returns a JSON


# its a standard HTTP method for submitting data to be processed
@app.post("/predict")  # this used to send a complete transaction to the API.
def predict(transaction: Transaction):
    transaction_df = pd.DataFrame([transaction.model_dump()])
    scaled_transaction = scaler.transform(transaction_df)
    probabilities = model.predict_proba(scaled_transaction)
    fraud_probability = probabilities[0][1]
    prediction = model.predict(scaled_transaction)
    # convert probability to percentage
    fraud_percentage = fraud_probability * 100
    # determine risk level and recommend action
    if fraud_percentage < 30:
        risk_level = "low"
        recommended_action = "Approve Transaction"

    elif fraud_percentage < 70:
        risk_level = "Medium"
        recommended_action = "Send for manual review"

    else:
        risk_level = "High"
        recommended_action = "Block Transaction Immediately"

    return {
        "prediction": "Fraud" if prediction[0] == 1 else "Legitimate",
        "Fraud_probability": f"{fraud_percentage:2f}%",
        "Risk_level": risk_level,
        "Recommended_action": recommended_action,
    }
