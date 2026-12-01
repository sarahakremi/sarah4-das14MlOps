"""Tests unitaires des fonctions de model_pipeline.py."""
import os
import sys

# Permet d'importer model_pipeline.py qui est dans le dossier parent
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model_pipeline import prepare_data, train_model  # noqa: E402


def test_prepare_data_split_80_20():
    """prepare_data doit couper les données en 80 % train / 20 % test."""
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_test) / (len(x_train) + len(x_test)) == 0.2


def test_train_model_predit_0_ou_1():
    """Le modèle entraîné ne doit prédire que 0 (reste) ou 1 (quitte)."""
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train)
    predictions = model.predict(x_test)
    assert set(predictions).issubset({0, 1})
