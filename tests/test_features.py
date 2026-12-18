import pandas as pd

from src.features import build_features, clean_trips, hourly_demand


def test_clean_trips_removes_bad_rows():
    df = pd.DataFrame({
        "tpep_pickup_datetime": pd.to_datetime(
            ["2024-01-05 10:00", "2002-12-31 10:00", "2024-01-05 11:00", "2024-01-05 12:00"]
        ),
        "trip_distance": [2.0, 2.0, 0.0, 2.0],
        "fare_amount": [10.0, 10.0, 10.0, -5.0],
    })
    cleaned = clean_trips(df, "2024-01-01", "2024-03-01")
    assert len(cleaned) == 1


def test_hourly_demand_fills_missing_hours_with_zero():
    df = pd.DataFrame({
        "tpep_pickup_datetime": pd.to_datetime(["2024-01-01 00:10", "2024-01-01 05:20"]),
        "PULocationID": [1, 1],
    })
    demand = hourly_demand(df)
    assert len(demand) == 6
    assert demand["demand"].tolist() == [1, 0, 0, 0, 0, 1]


def test_lag_features_use_only_the_past():
    hours = pd.date_range("2024-01-01", periods=200, freq="h")
    demand = pd.DataFrame({"zone": 1, "hour_ts": hours, "demand": range(200)})
    feats = build_features(demand)
    assert len(feats) == 200 - 168
    assert (feats["lag_1"] == feats["demand"] - 1).all()
    assert (feats["lag_24"] == feats["demand"] - 24).all()
    assert (feats["lag_168"] == feats["demand"] - 168).all()