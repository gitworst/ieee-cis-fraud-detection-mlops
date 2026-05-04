"""Project configuration loaded from environment variables."""
import os

DAGSHUB_USER = os.getenv("DAGSHUB_USER", "gchal22")
REPO_NAME = os.getenv("DAGSHUB_REPO_NAME", "ieee-cis-fraud-detection-mlops")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "ieee-cis-fraud-champion")
DAGSHUB_TOKEN = os.getenv("DAGSHUB_TOKEN", "")

if not DAGSHUB_TOKEN:
    raise ValueError("DAGSHUB_TOKEN environment variable is required for MLflow/DagsHub tracking.")
