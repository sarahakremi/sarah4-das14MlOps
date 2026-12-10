"""
model_pipeline.py - Fonctions modularisées du pipeline ML (Churn_Modelling).
Atelier 2 - Modularisation du code (MLOps).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Charge le CSV, nettoie, encode, découpe en train/test et normalise.
    Returns: (x_train_scaled, x_test_scaled, y_train, y_test)
    """
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=1):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test. Returns: accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Prédit 0 (reste) ou 1 (quitte) pour des données déjà normalisées."""
    model = joblib.load(model_path)
    return model.predict(features)


# Ordre EXACT des colonnes utilisées à l'entraînement (X dans prepare_data)
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def predict_one(model, scaler, features):
    """Prédit pour UN client (dictionnaire de features). Renvoie 0 ou 1."""
    data = dict(features)
    # Même encodage que LabelEncoder à l'entraînement : Female -> 0, Male -> 1
    data["Gender"] = 1 if data["Gender"] == "Male" else 0
    df = pd.DataFrame([data], columns=FEATURES)
    df_scaled = scaler.transform(df)
    return int(model.predict(df_scaled)[0])


# Ordre EXACT des colonnes utilisées à l'entraînement (X dans prepare_data)
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def predict_one(model, scaler, features):
    """Prédit pour UN client (dictionnaire de features). Renvoie 0 ou 1."""
    data = dict(features)
    # Même encodage que LabelEncoder à l'entraînement : Female -> 0, Male -> 1
    data["Gender"] = 1 if data["Gender"] == "Male" else 0
    df = pd.DataFrame([data], columns=FEATURES)
    df_scaled = scaler.transform(df)
    return int(model.predict(df_scaled)[0])
