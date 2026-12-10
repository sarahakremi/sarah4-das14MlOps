"""
app.py - Atelier 4 : expose la fonction de prédiction via une API REST FastAPI.
Lancement : uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation : http://127.0.0.1:8000/docs
"""

from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict_one

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(
    title="API Churn Modelling",
    description="Prédit si un client va quitter la banque (1) ou rester (0).",
)

# Chargement UNE SEULE FOIS au démarrage (pas à chaque requête)
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


class Client(BaseModel):
    """Schéma des features attendues : nom + type + bornes."""

    CreditScore: int = Field(..., ge=300, le=900, description="Score de crédit")
    Gender: Literal["Male", "Female"] = Field(..., description="Sexe du client")
    Age: int = Field(..., ge=18, le=100, description="Âge")
    Tenure: int = Field(..., ge=0, le=10, description="Années dans la banque")
    Balance: float = Field(..., ge=0, description="Solde du compte")
    NumOfProducts: int = Field(..., ge=1, le=4, description="Nombre de produits")
    HasCrCard: int = Field(..., ge=0, le=1, description="A une carte de crédit (0/1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Membre actif (0/1)")
    EstimatedSalary: float = Field(..., ge=0, description="Salaire estimé")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "CreditScore": 600,
                    "Gender": "Female",
                    "Age": 45,
                    "Tenure": 3,
                    "Balance": 120000.0,
                    "NumOfProducts": 1,
                    "HasCrCard": 1,
                    "IsActiveMember": 0,
                    "EstimatedSalary": 80000.0,
                }
            ]
        }
    }


@app.get("/health")
def health():
    """Indique si l'API tourne et si le modèle est chargé."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predire(client: Client):
    """Reçoit un client en JSON et renvoie la prédiction."""
    try:
        prediction = predict_one(model, scaler, client.model_dump())
    except Exception as erreur:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {erreur}")
    message = "Le client va quitter la banque" if prediction == 1 else "Le client reste"
    return {"prediction": prediction, "resultat": message}
