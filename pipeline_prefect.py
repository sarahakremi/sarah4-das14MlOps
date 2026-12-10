"""
pipeline_prefect.py - Atelier 3 : pipeline MLOps orchestré avec Prefect.
Lancement : python pipeline_prefect.py --flow all | code | train | evaluate | predict
"""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# On ne vérifie QUE nos fichiers (pas venv/ !)
FICHIERS_PROJET = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def lancer_commande(commande, arreter_si_erreur=True):
    """Exécute une commande du terminal depuis Python et affiche le résultat."""
    print(f">>> {' '.join(commande)}")
    resultat = subprocess.run(commande, capture_output=True, text=True)  # nosec B603
    print(resultat.stdout, resultat.stderr)
    if arreter_si_erreur and resultat.returncode != 0:
        raise RuntimeError(f"Échec : {' '.join(commande)}")
    return resultat.returncode


# ============ TASKS : dépendances + code ============


@task(name="0. Récupérer le projet (git pull)")
def recuperer_projet():
    """Récupère la dernière version du code depuis GitHub."""
    import os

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
    # Ne bloque pas le pipeline : on affiche juste les avertissements
    lancer_commande(
        ["flake8", "--max-line-length=100", *FICHIERS_PROJET], arreter_si_erreur=False
    )


@task(name="Code 3. Sécurité (bandit)")
def securite_code():
    lancer_commande(["bandit", "-ll", *FICHIERS_PROJET])


@task(name="Code 4. Tests unitaires (pytest)")
def tests_unitaires():
    lancer_commande([sys.executable, "-m", "pytest", "-v", "tests/"])


# ============ TASKS : données + modèle ============


@task(name="2. Préparation des données")
def task_preparer_donnees():
    return prepare_data("Churn_Modelling.csv")


@task(name="3. Entraînement du modèle")
def task_entrainer_modele(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="4. Sauvegarder le modèle")
def task_sauvegarder_modele(model):
    save_model(model, "model.joblib")


@task(name="5. Charger le modèle")
def task_charger_modele():
    return load_model("model.joblib")


@task(name="6. Évaluer le modèle")
def task_evaluer_modele(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="7. Prédiction")
def task_predire(x_test):
    predictions = predict(x_test[:10], "model.joblib")
    print(f"Prédictions pour 10 clients : {predictions}")
    return predictions


# Écoute sur toutes les interfaces : nécessaire pour joindre l'API
# depuis Windows quand elle tourne dans WSL (dev local uniquement).
HOST_API = "0.0.0.0"  # nosec B104


@task(name="8. Lancer l'API FastAPI")
def lancer_api():
    """Lance Uvicorn. Le serveur reste allumé jusqu'à Ctrl+C."""
    commande = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        HOST_API,
        "--port",
        "8000",
    ]
    print("API sur http://127.0.0.1:8000/docs")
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
def train_flow():
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model = task_entrainer_modele(x_train, y_train)
    task_sauvegarder_modele(model)


@flow(name="evaluate")
def evaluate_flow():
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model = task_charger_modele()
    task_evaluer_modele(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    task_predire(x_test)


@flow(name="all")
def all_flow():
    """Pipeline complet."""
    recuperer_projet()
    installer_dependances()
    # Étapes liées au code, AVANT les données
    formatage_code()
    qualite_code()
    securite_code()
    tests_unitaires()
    # Étapes données / modèle
    x_train, x_test, y_train, y_test = task_preparer_donnees()
    model = task_entrainer_modele(x_train, y_train)
    task_sauvegarder_modele(model)
    task_evaluer_modele(model, x_test, y_test)
    task_predire(x_test)


@flow(name="api")
def api_flow():
    """Démarre l'API FastAPI (ne se termine pas : Ctrl+C pour arrêter)."""
    lancer_api()


FLOWS = {
    "api": api_flow,
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
