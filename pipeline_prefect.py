"""
pipeline_prefect.py - Pipeline MLOps orchestré avec Prefect (ateliers 3, 4 et 5).

Exemples :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train --n_estimators 200 --max_depth 10
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow mlflow
"""

import argparse
import os
import subprocess  # nosec B404
import sys
from typing import Optional

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    evaluate_model_mlflow,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model_mlflow,
)

# On ne vérifie QUE nos fichiers (pas venv/ !)
FICHIERS_PROJET = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]

# Écoute sur toutes les interfaces : nécessaire pour joindre les serveurs
# depuis Windows quand ils tournent dans WSL (dev local uniquement).
HOST = "0.0.0.0"  # nosec B104


def lancer_commande(commande, arreter_si_erreur=True):
    """Exécute une commande du terminal depuis Python et affiche le résultat."""
    print(f">>> {' '.join(commande)}")
    resultat = subprocess.run(commande, capture_output=True, text=True)  # nosec B603
    print(resultat.stdout, resultat.stderr)
    if arreter_si_erreur and resultat.returncode != 0:
        raise RuntimeError(f"Échec : {' '.join(commande)}")
    return resultat.returncode


# ============ TASKS : git + dépendances + code ============


@task(name="0. Récupérer le projet (git pull)")
def recuperer_projet():
    """Récupère la dernière version du code depuis GitHub."""
    if os.path.isdir(".git"):
        lancer_commande(["git", "pull"], arreter_si_erreur=False)
    else:
        print("Pas de dépôt Git : étape ignorée.")


@task(name="1. Installer les dépendances")
def installer_dependances():
    lancer_commande(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )


@task(name="Code 1. Formatage (black)")
def formatage_code():
    lancer_commande(["black", *FICHIERS_PROJET])


@task(name="Code 2. Qualité (flake8)")
def qualite_code():
    lancer_commande(
        ["flake8", "--max-line-length=100", *FICHIERS_PROJET], arreter_si_erreur=False
    )


@task(name="Code 3. Sécurité (bandit)")
def securite_code():
    lancer_commande(["bandit", "-ll", *FICHIERS_PROJET])


@task(name="Code 4. Tests unitaires (pytest)")
def tests_unitaires():
    lancer_commande([sys.executable, "-m", "pytest", "-v", "tests/"])


# ============ TASKS : données + modèle (+ MLflow) ============


@task(name="2. Préparation des données")
def task_preparer_donnees():
    return prepare_data("Churn_Modelling.csv")


@task(name="3. Entraînement du modèle (+ MLflow)")
def task_entrainer_modele(x_train, y_train, n_estimators, max_depth):
    """Renvoie (model, run_id) : le run_id sert à l'évaluation."""
    return train_model_mlflow(x_train, y_train, n_estimators, max_depth)


@task(name="4. Sauvegarder le modèle")
def task_sauvegarder_modele(model):
    save_model(model, "model.joblib")


@task(name="5. Charger le modèle")
def task_charger_modele():
    return load_model("model.joblib")


@task(name="6. Évaluer le modèle (+ MLflow)")
def task_evaluer_modele_mlflow(model, x_test, y_test, run_id):
    return evaluate_model_mlflow(model, x_test, y_test, run_id)


@task(name="6. Évaluer le modèle")
def task_evaluer_modele(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="7. Prédiction")
def task_predire(x_test):
    predictions = predict(x_test[:10], "model.joblib")
    print(f"Prédictions pour 10 clients : {predictions}")
    return predictions


# ============ TASKS : serveurs ============


@task(name="8. Lancer l'API FastAPI")
def lancer_api():
    """Lance Uvicorn. Le serveur reste allumé jusqu'à Ctrl+C."""
    commande = [sys.executable, "-m", "uvicorn", "app:app"]
    commande += ["--host", HOST, "--port", "8000"]
    print("API sur http://127.0.0.1:8000/docs")
    subprocess.run(commande, check=True)  # nosec B603


@task(name="9. Lancer le serveur MLflow")
def lancer_mlflow():
    """Lance le serveur MLflow (base SQLite). Reste allumé jusqu'à Ctrl+C."""
    commande = ["mlflow", "server", "--backend-store-uri", "sqlite:///mlflow.db"]
    commande += ["--host", HOST, "--port", "5000"]
    print("MLflow sur http://127.0.0.1:5000")
    subprocess.run(commande, check=True)  # nosec B603


# ============ FLOWS ============


@flow(name="code")
def code_flow():
    """Formatage -> Qualité -> Sécurité -> Tests."""
    formatage_code()
    qualite_code()
    securite_code()
    tests_unitaires()


@flow(name="train")
def train_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    """Préparation -> Entraînement (run MLflow) -> Sauvegarde -> Évaluation."""
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model, run_id = task_entrainer_modele(x_train, y_train, n_estimators, max_depth)
    task_sauvegarder_modele(model)
    task_evaluer_modele_mlflow(model, x_test, y_test, run_id)


@flow(name="evaluate")
def evaluate_flow():
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model = task_charger_modele()
    task_evaluer_modele(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    task_predire(x_test)


@flow(name="api")
def api_flow():
    """Démarre l'API FastAPI (ne se termine pas : Ctrl+C pour arrêter)."""
    lancer_api()


@flow(name="mlflow")
def mlflow_flow():
    """Démarre le serveur MLflow (ne se termine pas : Ctrl+C pour arrêter)."""
    lancer_mlflow()


@flow(name="all")
def all_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    """Pipeline complet."""
    recuperer_projet()
    installer_dependances()
    formatage_code()
    qualite_code()
    securite_code()
    tests_unitaires()
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model, run_id = task_entrainer_modele(x_train, y_train, n_estimators, max_depth)
    task_sauvegarder_modele(model)
    task_evaluer_modele_mlflow(model, x_test, y_test, run_id)
    task_predire(x_test)


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "api": api_flow,
    "mlflow": mlflow_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    parser.add_argument("--n_estimators", type=int, default=100, help="Nombre d'arbres")
    parser.add_argument("--max_depth", type=int, default=None, help="Profondeur max")
    args = parser.parse_args()

    if args.flow in ("all", "train", "entrainement"):
        FLOWS[args.flow](n_estimators=args.n_estimators, max_depth=args.max_depth)
    else:
        FLOWS[args.flow]()
