from utils.config_loader import load_config

if __name__ == "__main__":
    print("=== Base config ===")
    print(load_config("config/base.yaml"))

    print("\n=== XGBoost config (inherits base) ===")
    print(load_config("config/xgboost.yaml"))

    print("\n=== LSTM config (inherits base) ===")
    print(load_config("config/lstm.yaml"))