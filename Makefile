.PHONY: mlflow mlflow-stop

# Démarre le serveur MLflow en arrière-plan
mlflow:
	nohup mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 &
	@echo "MLflow sur http://127.0.0.1:5000"

# Arrête le serveur MLflow
mlflow-stop:
	-pkill -f "mlflow server"
	@echo "MLflow arrêté"
