
.PHONY: mlflow mlflow-stop

mlflow:
	@if curl -fsS http://127.0.0.1:5000/health >/dev/null; then \
		echo "MLflow server is already running."; \
	else \
		nohup mlflow server \
			--backend-store-uri sqlite:///mlflow.db \
			--host 0.0.0.0 \
			--port 5000 > mlflow.log 2>&1 & \
		echo "Starting MLflow server..."; \
	fi

mlflow-stop:
	@pkill -f '[m]lflow server' || true
	@echo "MLflow server stopped."
