import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.features import clean_trips, hourly_demand, build_features

FEATURES = ["zone", "hour", "dow", "is_weekend", "lag_1", "lag_24", "lag_168", "roll_3"]


def load_data():
    frames = [pd.read_parquet(f"data/yellow_tripdata_2024-0{m}.parquet") for m in (1, 2)]
    df = clean_trips(pd.concat(frames), "2024-01-01", "2024-03-01")
    return build_features(hourly_demand(df))


def main():
    data = load_data()

    # Time-based split: test on the final 7 days, train on everything before
    cutoff = data["hour_ts"].max() - pd.Timedelta(days=7)
    train = data[data["hour_ts"] <= cutoff]
    test = data[data["hour_ts"] > cutoff]

    # Baseline: "same hour last week"
    baseline_mae = mean_absolute_error(test["demand"], test["lag_168"])

    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42)
    model = lgb.LGBMRegressor(**params)
    model.fit(train[FEATURES], train["demand"])

    preds = model.predict(test[FEATURES]).clip(min=0)
    mae = mean_absolute_error(test["demand"], preds)
    improvement = (baseline_mae - mae) / baseline_mae * 100

    mlflow.set_experiment("ride-demand")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metric("baseline_mae", baseline_mae)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("improvement_pct", improvement)

    joblib.dump(model, "model.joblib")

    print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")
    print(f"Baseline MAE (same hour last week): {baseline_mae:.2f}")
    print(f"LightGBM MAE: {mae:.2f}")
    print(f"Improvement: {improvement:.1f}%")


if __name__ == "__main__":
    main()