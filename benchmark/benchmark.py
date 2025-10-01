import os
import boto3
import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error

S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "minioadmin")

MODELS_BUCKET = os.getenv("MODELS_BUCKET", "models-bucket")
PROCESSED_BUCKET = os.getenv("PROCESSED_BUCKET", "processed-bucket")
RESULTS_BUCKET = os.getenv("RESULTS_BUCKET", "benchmark-results")

VALIDATION_FILE = os.getenv("VALIDATION_FILE", "validation.csv")  

def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )


def download_from_s3(s3, bucket, key, local_path):
    print(f"Downloading {bucket}/{key} → {local_path}")
    s3.download_file(bucket, key, local_path)


def upload_to_s3(s3, local_path, bucket, key):
    print(f"Uploading {local_path} → {bucket}/{key}")
    s3.upload_file(local_path, bucket, key)


def benchmark():
    s3 = get_s3_client()

    download_from_s3(s3, PROCESSED_BUCKET, VALIDATION_FILE, VALIDATION_FILE)
    df = pd.read_csv(VALIDATION_FILE)

    if "target" not in df.columns:
        raise ValueError("Validation file must contain a 'target' column.")

    X_val = df.drop("target", axis=1)
    y_val = df["target"]

    results = []

    models = s3.list_objects_v2(Bucket=MODELS_BUCKET).get("Contents", [])
    if not models:
        print("No models found in models bucket.")
        return

    for m in models:
        key = m["Key"]
        if not key.endswith(".pkl"):
            continue

        local_model_path = os.path.basename(key)
        download_from_s3(s3, MODELS_BUCKET, key, local_model_path)

        try:
            model = joblib.load(local_model_path)
            preds = model.predict(X_val)
            rmse = mean_squared_error(y_val, preds, squared=False)
            results.append({"model": key, "rmse": rmse})
            print(f"{key}: RMSE = {rmse:.4f}")
        except Exception as e:
            print(f"Error evaluating {key}: {e}")

    if results:
        leaderboard = pd.DataFrame(results).sort_values("rmse")
        leaderboard_file = "leaderboard.csv"
        leaderboard.to_csv(leaderboard_file, index=False)
        upload_to_s3(s3, leaderboard_file, RESULTS_BUCKET, "leaderboard.csv")
        print("Leaderboard uploaded successfully.")
    else:
        print("No valid models were evaluated.")


if __name__ == "__main__":
    benchmark()
