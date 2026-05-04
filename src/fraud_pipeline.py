import gc
import json
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_STATE = 42


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns and convert object columns to category."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            if str(col_type).startswith("int"):
                df[col] = pd.to_numeric(df[col], downcast="integer")
            else:
                df[col] = pd.to_numeric(df[col], downcast="float")
        else:
            df[col] = df[col].astype("category")
    return df


def fix_test_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Kaggle test_identity sometimes uses id-01 style names; train uses id_01."""
    rename_map = {c: c.replace("-", "_") for c in df.columns if c.startswith("id-")}
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def load_ieee_data(data_dir: str = "data/raw", use_sample: bool = False, sample_rows: int = 100000):
    data_dir = Path(data_dir)
    nrows = sample_rows if use_sample else None

    train_transaction = pd.read_csv(data_dir / "train_transaction.csv", nrows=nrows)
    train_identity = pd.read_csv(data_dir / "train_identity.csv")
    test_transaction = pd.read_csv(data_dir / "test_transaction.csv", nrows=nrows)
    test_identity = pd.read_csv(data_dir / "test_identity.csv")

    test_identity = fix_test_identity_columns(test_identity)

    train_transaction = reduce_mem_usage(train_transaction)
    train_identity = reduce_mem_usage(train_identity)
    test_transaction = reduce_mem_usage(test_transaction)
    test_identity = reduce_mem_usage(test_identity)

    train_df = train_transaction.merge(train_identity, on="TransactionID", how="left")
    test_df = test_transaction.merge(test_identity, on="TransactionID", how="left")

    del train_transaction, train_identity, test_transaction, test_identity
    gc.collect()

    y = train_df["isFraud"].astype(int)
    X = train_df.drop(columns=["isFraud"])
    test_ids = test_df["TransactionID"]

    return X, y, test_df, test_ids


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering transformer that runs inside sklearn Pipeline."""

    def __init__(self, feature_set: str = "basic"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        if "TransactionDT" in df.columns:
            df["Transaction_hour"] = (df["TransactionDT"].astype(float) / 3600) % 24
            df["Transaction_day"] = df["TransactionDT"].astype(float) / (3600 * 24)

        if "TransactionAmt" in df.columns:
            amount = df["TransactionAmt"].astype(float)
            df["TransactionAmt_log"] = np.log1p(amount)
            df["TransactionAmt_decimal"] = ((amount - np.floor(amount)) * 1000).astype(float)

        if self.feature_set in ["basic", "extended"]:
            if "card1" in df.columns and "TransactionAmt" in df.columns:
                card1_mean = df.groupby("card1", observed=False)["TransactionAmt"].transform("mean")
                df["TransactionAmt_to_card1_mean"] = df["TransactionAmt"].astype(float) / (card1_mean.astype(float) + 1)

            if "ProductCD" in df.columns and "TransactionAmt" in df.columns:
                prod_mean = df.groupby("ProductCD", observed=False)["TransactionAmt"].transform("mean")
                df["TransactionAmt_to_ProductCD_mean"] = df["TransactionAmt"].astype(float) / (prod_mean.astype(float) + 1)

            if "addr1" in df.columns:
                df["has_addr1"] = df["addr1"].notna().astype(int)

            if "dist1" in df.columns:
                df["has_dist1"] = df["dist1"].notna().astype(int)

        if self.feature_set == "extended":
            if "card1" in df.columns and "card2" in df.columns:
                df["card1_card2"] = df["card1"].astype(str) + "_" + df["card2"].astype(str)

            if "P_emaildomain" in df.columns:
                df["P_email_prefix"] = df["P_emaildomain"].astype(str).str.split(".").str[0]

            if "R_emaildomain" in df.columns:
                df["R_email_prefix"] = df["R_emaildomain"].astype(str).str.split(".").str[0]

            if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
                df["same_email_domain"] = (
                    df["P_emaildomain"].astype(str) == df["R_emaildomain"].astype(str)
                ).astype(int)

        if "TransactionID" in df.columns:
            df = df.drop(columns=["TransactionID"])

        return df


def get_encoder(encoding_type: str):
    if encoding_type == "onehot":
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=True, max_categories=20)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=True)

    if encoding_type == "ordinal":
        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )

    raise ValueError(f"Unknown encoding type: {encoding_type}")


def build_preprocessor(config: Dict, X_sample: pd.DataFrame) -> Pipeline:
    feature_engineer = FraudFeatureEngineer(feature_set=config["feature_set"])
    sample = feature_engineer.fit_transform(X_sample.head(5000).copy())

    numeric_cols = sample.select_dtypes(exclude=["object", "category"]).columns.tolist()
    categorical_cols = sample.select_dtypes(include=["object", "category"]).columns.tolist()

    # Avoid one-hot memory explosion on very high-cardinality categoricals.
    if config["encoding"] == "onehot":
        safe_cat_cols = []
        for col in categorical_cols:
            if sample[col].nunique(dropna=True) <= config.get("max_onehot_categories", 30):
                safe_cat_cols.append(col)
        categorical_cols = safe_cat_cols

    numeric_steps = [("imputer", SimpleImputer(strategy=config["num_imputer"]))]
    if config.get("scaler", False):
        numeric_steps.append(("scaler", StandardScaler(with_mean=False)))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", get_encoder(config["encoding"])),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", feature_engineer),
            ("preprocessor", preprocessor),
        ]
    )


def build_model(model_name: str, params: Dict):
    if model_name == "LogisticRegression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            **params,
        )

    if model_name == "RandomForest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample",
            **params,
        )

    if model_name == "XGBoost":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="auc",
            tree_method="hist",
            n_jobs=-1,
            **params,
        )

    if model_name == "LightGBM":
        return LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **params,
        )

    raise ValueError(f"Unknown model: {model_name}")


def build_selector(selector_name: str, selector_params: Dict = None):
    selector_params = selector_params or {}

    if selector_name == "none":
        return "passthrough"

    if selector_name == "kbest":
        return SelectKBest(score_func=mutual_info_classif, k=selector_params.get("k", 200))

    if selector_name == "tree":
        return SelectFromModel(
            ExtraTreesClassifier(
                n_estimators=50,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced",
            ),
            threshold=selector_params.get("threshold", "median"),
        )

    raise ValueError(f"Unknown selector: {selector_name}")


def build_pipeline(config: Dict, X_reference: pd.DataFrame) -> Pipeline:
    preprocessing = build_preprocessor(config, X_reference)
    selector = build_selector(config["selector"], config.get("selector_params"))
    model = build_model(config["model_name"], config["model_params"])

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("selector", selector),
            ("model", model),
        ]
    )


def flatten_params(d: Dict, parent_key: str = "", sep: str = ".") -> Dict:
    items = {}
    for key, value in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            items.update(flatten_params(value, new_key, sep=sep))
        else:
            items[new_key] = value
    return items


def make_time_sorted_data(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    sort_idx = X["TransactionDT"].sort_values().index
    X_sorted = X.loc[sort_idx].reset_index(drop=True)
    y_sorted = y.loc[sort_idx].reset_index(drop=True)
    return X_sorted, y_sorted


def run_experiments(
    experiments: List[Dict],
    X_sorted: pd.DataFrame,
    y_sorted: pd.Series,
    model_name: str,
    artifact_dir: str,
    n_splits: int = 3,
) -> pd.DataFrame:
    cv = TimeSeriesSplit(n_splits=n_splits)
    results = []

    for config in experiments:
        run_name = config["run_name"]
        print(f"Running: {run_name}")

        pipe = build_pipeline(config, X_sorted)

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags(
                {
                    "model_architecture": model_name,
                    "stage": config["stage"],
                    "competition": "ieee-fraud-detection",
                    "metric": "ROC_AUC",
                }
            )
            mlflow.log_params(flatten_params(config))

            cv_results = cross_validate(
                estimator=pipe,
                X=X_sorted,
                y=y_sorted,
                cv=cv,
                scoring="roc_auc",
                return_train_score=True,
                n_jobs=1,
            )

            train_auc_mean = float(cv_results["train_score"].mean())
            valid_auc_mean = float(cv_results["test_score"].mean())
            valid_auc_std = float(cv_results["test_score"].std())
            overfit_gap = train_auc_mean - valid_auc_mean

            mlflow.log_metrics(
                {
                    "cv_train_auc_mean": train_auc_mean,
                    "cv_valid_auc_mean": valid_auc_mean,
                    "cv_valid_auc_std": valid_auc_std,
                    "overfit_gap": overfit_gap,
                }
            )

            results.append(
                {
                    "run_name": run_name,
                    "model_name": config["model_name"],
                    "stage": config["stage"],
                    "feature_set": config["feature_set"],
                    "encoding": config["encoding"],
                    "selector": config["selector"],
                    "cv_train_auc_mean": train_auc_mean,
                    "cv_valid_auc_mean": valid_auc_mean,
                    "cv_valid_auc_std": valid_auc_std,
                    "overfit_gap": overfit_gap,
                }
            )

    results_df = pd.DataFrame(results).sort_values("cv_valid_auc_mean", ascending=False).reset_index(drop=True)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_path = artifact_dir / f"{model_name}_leaderboard.csv"
    results_df.to_csv(leaderboard_path, index=False)

    with mlflow.start_run(run_name=f"{model_name}_Results_Summary"):
        mlflow.set_tags({"model_architecture": model_name, "stage": "Results Summary"})
        mlflow.log_artifact(str(leaderboard_path))

    return results_df


def save_best_pipeline(
    results_df: pd.DataFrame,
    experiments: List[Dict],
    X_sorted: pd.DataFrame,
    y_sorted: pd.Series,
    model_name: str,
    artifact_dir: str,
) -> Dict:
    best_run_name = results_df.iloc[0]["run_name"]
    best_config = next(cfg for cfg in experiments if cfg["run_name"] == best_run_name)

    final_pipe = build_pipeline(best_config, X_sorted)
    final_pipe.fit(X_sorted, y_sorted)

    with mlflow.start_run(run_name=f"{model_name}_Final_Pipeline") as run:
        mlflow.set_tags(
            {
                "model_architecture": model_name,
                "stage": "Final Pipeline",
                "competition": "ieee-fraud-detection",
            }
        )
        mlflow.log_params(flatten_params(best_config))
        mlflow.log_metric("best_cv_valid_auc_mean", float(results_df.iloc[0]["cv_valid_auc_mean"]))
        mlflow.log_metric("best_overfit_gap", float(results_df.iloc[0]["overfit_gap"]))

        model_info = mlflow.sklearn.log_model(
            sk_model=final_pipe,
            artifact_path="model",
            input_example=X_sorted.head(5),
            code_paths=["src/fraud_pipeline.py"],
            pyfunc_predict_fn="predict_proba",
        )

        summary = {
            "model_name": model_name,
            "best_run_name": best_run_name,
            "best_config": best_config,
            "best_cv_valid_auc_mean": float(results_df.iloc[0]["cv_valid_auc_mean"]),
            "best_overfit_gap": float(results_df.iloc[0]["overfit_gap"]),
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        }

        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        summary_path = artifact_dir / f"{model_name}_best_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(str(summary_path))

    print("Best run:", best_run_name)
    print("Best AUC:", summary["best_cv_valid_auc_mean"])
    print("Model URI:", summary["model_uri"])
    return summary
