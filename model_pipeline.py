"""
model_pipeline.py
Fonctions modularisées du pipeline ML (dataset Churn_Modelling).
Ateliers 2 (modularisation), 4 (predict_one pour l'API) et 5 (MLflow).
"""

import os
import subprocess  # nosec B404

import joblib
import matplotlib

matplotlib.use(
    "Agg"
)  # pas de fenêtre graphique : on enregistre l'image dans un fichier
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

# ============ Configuration MLflow ============
# Adresse du serveur MLflow (modifiable par la variable d'environnement)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn-modelling"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

TEST_SIZE = 0.2
RANDOM_STATE = 1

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


# ============ Atelier 2 : fonctions de base ============
def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Charge le CSV, nettoie, encode, découpe en train/test et normalise."""
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None, random_state=1):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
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


# ============ Atelier 4 : prédiction d'un client (API) ============
def predict_one(model, scaler, features):
    """Prédit pour UN client (dictionnaire de features). Renvoie 0 ou 1."""
    data = dict(features)
    # Même encodage que LabelEncoder à l'entraînement : Female -> 0, Male -> 1
    data["Gender"] = 1 if data["Gender"] == "Male" else 0
    df = pd.DataFrame([data], columns=FEATURES)
    df_scaled = scaler.transform(df)
    return int(model.predict(df_scaled)[0])


# ============ Atelier 5 : MLflow ============
def get_git_commit():
    """Renvoie le hash court du commit Git actuel (ou 'inconnu')."""
    try:
        resultat = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return resultat.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "inconnu"


def train_model_mlflow(
    x_train, y_train, n_estimators=100, max_depth=None, run_name=None
):
    """Entraîne le modèle DANS un run MLflow.

    Enregistre paramètres, tags et modèle. Returns: (model, run_id)
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    if run_name is None:
        run_name = f"rf-{n_estimators}-arbres-prof-{max_depth}"

    with mlflow.start_run(run_name=run_name) as run:
        # 1) Paramètres : les réglages d'entrée
        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "train_size": len(x_train),
            }
        )
        # 2) Tags : des étiquettes pour retrouver le run
        mlflow.set_tags(
            {
                "auteur": "Sarah Akremi",
                "modele": "RandomForestClassifier",
                "git_commit": get_git_commit(),
            }
        )
        # 3) Entraînement (fonction de l'atelier 2)
        model = train_model(x_train, y_train, n_estimators, max_depth)
        # 4) Le modèle lui-même, avec un exemple d'entrée (=> signature)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train[:5],
            # Modèle entraîné par nous : on fait confiance aux arbres (Tree)
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        run_id = run.info.run_id

    print(f"Run MLflow créé : {run_id}")
    return model, run_id


def evaluate_model_mlflow(model, x_test, y_test, run_id):
    """Évalue le modèle et enregistre métriques + artefacts dans LE MÊME run."""
    y_pred = model.predict(x_test)
    metriques = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }
    print(f"Métriques : {metriques}")

    # On ROUVRE le run de l'entraînement (sinon les métriques iraient ailleurs)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metriques)

        # Artefact 1 : matrice de confusion (image)
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
        plt.title("Matrice de confusion")
        plt.savefig("confusion_matrix.png")
        plt.close()
        mlflow.log_artifact("confusion_matrix.png")

        # Artefact 2 : rapport de classification (texte)
        mlflow.log_text(
            classification_report(y_test, y_pred), "classification_report.txt"
        )
    return metriques
