"""
register_model.py - Atelier 5, étape 5 : Model Registry.
Enregistre les 2 meilleurs runs (selon le F1) et pose les alias
champion (meilleur) et challenger (deuxième).
"""
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()
NOM_MODELE = "churn-modelling"

# 1) Récupérer les runs terminés, triés par F1 décroissant
experiment = client.get_experiment_by_name("churn-modelling")
runs = client.search_runs(
    [experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1 DESC"],
)

# 2) Garder les 2 meilleurs runs (noms différents, avec un F1)
meilleurs, noms_vus = [], set()
for run in runs:
    nom = run.info.run_name
    if "f1" in run.data.metrics and nom not in noms_vus:
        meilleurs.append(run)
        noms_vus.add(nom)
    if len(meilleurs) == 2:
        break

# 3) Enregistrer chaque run comme une version + poser l'alias
for run, alias in zip(meilleurs, ["champion", "challenger"]):
    f1 = run.data.metrics["f1"]
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", NOM_MODELE)
    client.set_registered_model_alias(NOM_MODELE, alias, version.version)
    client.update_model_version(
        NOM_MODELE,
        version.version,
        description=f"{run.info.run_name} - F1 = {f1:.4f}",
    )
    print(f"Version {version.version} : {run.info.run_name} (F1={f1:.4f}) -> @{alias}")
