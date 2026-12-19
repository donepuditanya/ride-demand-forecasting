# 🚕 Ride Demand Forecasting

![CI](https://github.com/donepuditanya/ride-demand-forecasting/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://ride-demand-forecasting-dyekbsmvwsbzxahsps3mn9.streamlit.app/

End-to-end ML project that predicts hourly taxi pickups for each NYC zone.
Trained on 6M+ real trips (NYC TLC yellow taxi data, Jan-Feb 2024).

![Dashboard](docs/dashboard.png)

## Results
Evaluated on the final 7 days, which the model never saw during training.

| Model | MAE (rides per zone per hour) |
|---|---|
| Baseline: same hour last week | 3.75 |
| **LightGBM** | **2.79** |

**25.7% lower error than the baseline.**

## How it works
1. **Cleaning:** removed impossible rows (wrong dates, zero distance, negative fares).
2. **Target:** pickups per zone per hour, with missing hours filled as 0.
3. **Features:** hour, day of week, weekend flag, demand 1h / 24h / 168h ago, 3-hour rolling mean. All lags look only at the past, so there is no data leakage.
4. **Validation:** time-based split (train on the past, test on the last week).
5. **Tracking:** every run is logged in MLflow.
6. **Serving:** FastAPI service in Docker, with automated tests in GitHub Actions.

## Screenshots
| API | MLflow |
|---|---|
| ![API](docs/api.png) | ![MLflow](docs/mlflow.png) |

## Tech stack
Python, pandas, LightGBM, MLflow, FastAPI, pytest, Docker, GitHub Actions, Streamlit

## Run locally
```bash
pip install -r requirements.txt
python -m src.train
uvicorn api.main:app --reload     # API docs at http://127.0.0.1:8000/docs
streamlit run app/dashboard.py    # dashboard
```

## Data
[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Download the Jan-Feb 2024 yellow taxi parquet files and the zone lookup CSV into `data/`.

## Project structure
```
api/        FastAPI prediction service
app/        Streamlit dashboard
src/        Feature engineering and training
tests/      pytest tests
notebooks/  Exploratory data analysis
reports/    Saved test predictions and metrics
```