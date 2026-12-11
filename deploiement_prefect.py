"""
deploiement_prefect.py - Déploiements Prefect (ateliers 3, 4 et 5).
Terminal 1 : prefect server start
Terminal 2 : python deploiement_prefect.py
Terminal 3 : prefect deployment run 'mlflow/ml-mlflow-server'
"""
from prefect import serve

from pipeline_prefect import all_flow, api_flow, evaluate_flow, mlflow_flow, train_flow

if __name__ == "__main__":
    # Pipeline complet : tous les jours à 08h00
    all_dep = all_flow.to_deployment(name="ml-pipeline-all", cron="0 8 * * *")

    # Entraînement + suivi MLflow : tous les jours à 09h00
    # Les paramètres sont modifiables au lancement (-p n_estimators=...)
    train_dep = train_flow.to_deployment(
        name="ml-pipeline-train",
        cron="0 9 * * *",
        parameters={"n_estimators": 300, "max_depth": None},
    )

    eval_dep = evaluate_flow.to_deployment(name="ml-pipeline-evaluate", cron="0 10 * * *")

    # Serveurs : lancement manuel (ils tournent en continu)
    mlflow_dep = mlflow_flow.to_deployment(name="ml-mlflow-server")
    api_dep = api_flow.to_deployment(name="ml-api-server")

    serve(all_dep, train_dep, eval_dep, mlflow_dep, api_dep)
