# 🚕 Ride Demand Forecasting

![CI](https://github.com/donepuditanya/ride-demand-forecasting/actions/workflows/ci.yml/badge.svg)

End-to-end ML project that predicts hourly taxi pickups per NYC zone.
LightGBM model, FastAPI service, Docker, MLflow tracking, GitHub Actions CI.

## Results
Evaluated on the final 7 days, which the model never saw during training.

| Model | MAE (rides per zone per hour) |
|---|---|
| Baseline: same hour last week | 3.75 |
| **LightGBM** | **2.79** |

**25.7% lower error than the baseline.**

## Tech stack
Python, pandas, LightGBM, MLflow, FastAPI, pytest, Docker, GitHub Actions, Streamlit

## Run locally
```bash
pip install -r requirements.txt
python -m src.train
uvicorn api.main:app --reload
```