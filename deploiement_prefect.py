"""
deploiement_prefect.py - Atelier 3, étape 5 : planification des flows.
Enregistre les flows comme "déploiements" planifiés, puis attend les ordres.
"""
from prefect import serve

from pipeline_prefect import all_flow, train_flow, evaluate_flow

if __name__ == "__main__":
    # cron "minute heure jour mois jour_semaine"
    # "0 8 * * *" = tous les jours à 08h00
    deploiement_all = all_flow.to_deployment(
        name="ml-pipeline-all", cron="0 8 * * *"
    )
    deploiement_train = train_flow.to_deployment(
        name="ml-pipeline-train", cron="0 9 * * *"
    )
    deploiement_evaluate = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate", cron="0 10 * * *"
    )

    # serve() = enregistre les déploiements sur le serveur
    #           ET reste allumé pour les exécuter (rôle de l'ouvrier)
    serve(deploiement_all, deploiement_train, deploiement_evaluate)
