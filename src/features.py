import pandas as pd


def clean_trips(df, start, end):
    """Remove impossible rows (bad dates, zero/negative distance or fare)."""
    return df[
        (df["tpep_pickup_datetime"] >= start)
        & (df["tpep_pickup_datetime"] < end)
        & (df["trip_distance"] > 0)
        & (df["trip_distance"] < 100)
        & (df["fare_amount"] > 0)
        & (df["fare_amount"] < 500)
    ]


def hourly_demand(df):
    """Count pickups per zone per hour, filling missing hours with 0."""
    hour_ts = df["tpep_pickup_datetime"].dt.floor("h")
    counts = df.groupby([df["PULocationID"], hour_ts]).size()
    counts.index.names = ["zone", "hour_ts"]

    zones = counts.index.get_level_values("zone").unique()
    hours = pd.date_range(hour_ts.min(), hour_ts.max(), freq="h")
    full_index = pd.MultiIndex.from_product([zones, hours], names=["zone", "hour_ts"])

    return counts.reindex(full_index, fill_value=0).rename("demand").reset_index()


def build_features(demand):
    """Add time and lag features. Lags look only at the past (no leakage)."""
    d = demand.sort_values(["zone", "hour_ts"]).copy()
    d["hour"] = d["hour_ts"].dt.hour
    d["dow"] = d["hour_ts"].dt.day_of_week
    d["is_weekend"] = (d["dow"] >= 5).astype(int)

    g = d.groupby("zone")["demand"]
    for lag in (1, 24, 168):
        d[f"lag_{lag}"] = g.shift(lag)
    d["roll_3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())

    return d.dropna().reset_index(drop=True)