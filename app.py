
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from model_pipeline import load_model, predict
import joblib

app = FastAPI(
    title="Bank Churn Prediction API",
    description="API de prédiction du départ des clients bancaires",
    version="1.0.0"
)

# Chargement du modèle et du scaler
model = load_model()
scaler = joblib.load("scaler.joblib")


# Schéma des données reçues
class CustomerFeatures(BaseModel):
    CreditScore: float = Field(ge=0)
    Gender: str
    Age: float = Field(gt=0)
    Tenure: float = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: float = Field(gt=0)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


@app.get("/")
def home():
    return {"message": "Bank Churn Prediction API is running"}


@app.post("/predict")
def predict_churn(customer: CustomerFeatures):

    try:
        gender = customer.Gender.strip().capitalize()

        if gender not in ["Female", "Male"]:
            raise HTTPException(
                status_code=400,
                detail="Gender doit être Female ou Male"
            )

        features = pd.DataFrame([{
            "CreditScore": customer.CreditScore,
            "Gender": 0 if gender == "Female" else 1,
            "Age": customer.Age,
            "Tenure": customer.Tenure,
            "Balance": customer.Balance,
            "NumOfProducts": customer.NumOfProducts,
            "HasCrCard": customer.HasCrCard,
            "IsActiveMember": customer.IsActiveMember,
            "EstimatedSalary": customer.EstimatedSalary
        }])

        prediction = predict(
            features,
            model=model,
            scaler=scaler
        )

        result = int(prediction[0])

        return {
            "prediction": result,
            "interpretation": (
                "Le client risque de quitter la banque"
                if result == 1
                else "Le client ne devrait pas quitter la banque"
            )
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
