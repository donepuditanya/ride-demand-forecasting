import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Ride Demand Forecasting", layout="wide")
st.title("🚕 Ride Demand Forecasting")
st.caption("LightGBM model trained on NYC yellow taxi trips (Jan-Feb 2024)")

metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
c1, c2, c3 = st.columns(3)
c1.metric("Baseline MAE (same hour last week)", f"{metrics['baseline_mae']:.2f}")
c2.metric("LightGBM MAE", f"{metrics['mae']:.2f}")
c3.metric("Improvement", f"{metrics['improvement_pct']:.1f}%")

df = pd.read_csv(ROOT / "reports" / "test_predictions.csv", parse_dates=["hour_ts"])
zone = st.selectbox("Pickup zone", sorted(df["Zone"].unique()))

sub = df[df["Zone"] == zone].set_index("hour_ts")[["demand", "predicted", "baseline"]]
sub.columns = ["Actual", "LightGBM", "Baseline (last week)"]
st.subheader(f"Predicted vs actual pickups per hour: {zone}")
st.caption("Held-out final 7 days, never seen during training")
st.line_chart(sub)