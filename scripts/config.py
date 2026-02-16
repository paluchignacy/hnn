# ---------------- MLflow Config (opcjonalny) ----------------
class Config:
    def __init__(self, project_id: str, token: str):
        if project_id.startswith("<") or token.startswith("<"):
            raise ValueError(
                "MLflow access configuration not found. "
                "Did you forget to set MLFLOW_PROJECT_ID and MLFLOW_TRACKING_TOKEN "
                "environment variables?"
            )
        self.PROJECT_ID = project_id
        self.MLFLOW_TRACKING_URI = (
            f'https://projects.task.gda.pl/api/v4/projects/{project_id}/ml/mlflow/'
        )
        self.MLFLOW_TRACKING_TOKEN = token
