import os
import pandas as pd
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_squared_error, mean_absolute_error
import boto3
import json

S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "minioadmin")
PROCESSED_BUCKET = os.getenv("PROCESSED_BUCKET", "processed-data")
RESULTS_BUCKET = os.getenv("RESULTS_BUCKET", "benchmark-results")
VALIDATION_FILE = "processed_data.parquet"

def download_from_s3(s3, bucket, key, local_path):
    print(f"[benchmark] Downloading {bucket}/{key} → {local_path}")
    s3.download_file(bucket, key, local_path)

def upload_file_to_s3(s3, local_path, bucket, key):
    with open(local_path, "rb") as f:
        s3.put_object(Bucket=bucket, Key=key, Body=f)
    print(f"[benchmark] Uploaded {key} → s3://{bucket}/{key}")

def benchmark():

    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )

    download_from_s3(s3, PROCESSED_BUCKET, VALIDATION_FILE, "validation.parquet")
    df = pd.read_parquet("validation.parquet")

    if not {"y_true", "y_pred"}.issubset(df.columns):
        print("[benchmark] WARNING: 'y_true'/'y_pred' missing, simulating for testing")
        df["y_true"] = np.random.rand(len(df))
        df["y_pred"] = df["y_true"] + np.random.normal(0, 0.1, len(df))

    y_true, y_pred = df["y_true"].values, df["y_pred"].values
    print(f"[benchmark] Validation set: {len(y_true)} rows")

    client = MlflowClient()
    experiments = client.search_experiments()
    print(f"[benchmark] Found {len(experiments)} experiments in MLflow")

    results_summary = []
    best_model = None
    best_weighted = float("inf")

    all_rmse, all_mae, all_mse = [], [], []

    for exp in experiments:
        for r in client.search_runs([exp.experiment_id]):
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            all_rmse.append(rmse)
            all_mae.append(mae)
            all_mse.append(mse)

    max_rmse, max_mae, max_mse = max(all_rmse), max(all_mae), max(all_mse)

    for exp in experiments:
        for r in client.search_runs([exp.experiment_id]):
            run_id = r.info.run_id
            params = r.data.params

            model_type = params.get("MODEL_TYPE", params.get("model_type", "Unknown"))

            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)

            rmse_n = rmse / max_rmse
            mae_n = mae / max_mae
            mse_n = mse / max_mse
            weighted_score = 0.5 * rmse_n + 0.3 * mae_n + 0.2 * mse_n

            with mlflow.start_run(run_id=run_id):
                mlflow.log_metric("rmse", rmse)
                mlflow.log_metric("mae", mae)
                mlflow.log_metric("mse", mse)
                mlflow.log_metric("weighted_score", weighted_score)
                mlflow.log_param("model_type", model_type)

            print(f"[benchmark] {model_type} ({run_id[:6]}): RMSE={rmse:.4f}, MAE={mae:.4f}, Weighted={weighted_score:.4f}")

            results_summary.append({
                "experiment": exp.name,
                "model_type": model_type,
                "run_id": run_id,
                "rmse": rmse,
                "mae": mae,
                "mse": mse,
                "weighted_score": weighted_score
            })

            if weighted_score < best_weighted:
                best_weighted = weighted_score
                best_model = {
                    "experiment": exp.name,
                    "run_id": run_id,
                    "model_type": model_type,
                    "score": weighted_score
                }

    results_df = pd.DataFrame(results_summary)
    results_df.to_csv("results.csv", index=False)
    with open("benchmark_results.json", "w") as f:
        json.dump({"results": results_summary, "best_model": best_model}, f, indent=2)

    upload_file_to_s3(s3, "results.csv", RESULTS_BUCKET, "results.csv")
    upload_file_to_s3(s3, "benchmark_results.json", RESULTS_BUCKET, "benchmark_results.json")

    print(f"\n [benchmark] Best model: {best_model['model_type']} ({best_model['run_id']}) with weighted_score={best_model['score']:.4f}")
    print("[benchmark] Benchmarking complete")

if __name__ == "__main__":
    benchmark()