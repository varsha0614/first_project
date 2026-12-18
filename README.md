# Airline Passenger Satisfaction — End-to-End ML & React Web App

An end-to-end machine learning project that predicts airline passenger satisfaction from 22 demographic, flight, and service-rating features (`129,880` passenger records), exposes the winning **XGBoost** model through a **FastAPI** REST API, and provides an interactive **React (Vite)** web interface for real-time predictions.

## Project Structure

```text
airline_website/
├── data/
│   └── airline_passenger_satisfaction.csv
├── notebooks/
│   └── ml_pipeline.py
├── eda_charts/
│   ├── 01_target_distribution.png
│   ├── 02_satisfaction_by_categories.png
│   ├── 03_age_and_distance_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_service_ratings_vs_satisfaction.png
│   ├── 06_model_comparison.png
│   ├── 07_roc_curves.png
│   └── 08_feature_importance.png
├── models/
│   ├── best_model.joblib
│   ├── encoders.joblib
│   ├── feature_columns.joblib
│   ├── model_metadata.joblib
│   └── scaler.joblib
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       └── index.css
├── requirements.txt
└── README.md
```

## Installation

### 1. Python Environment (ML Pipeline & FastAPI Backend)

```powershell
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (Optional — Artifacts Already Saved in `models/`)

```powershell
python notebooks/ml_pipeline.py
```

## Running the Application Locally

### Terminal 1 — Start the FastAPI Backend (`http://localhost:8000`)

```powershell
cd backend
uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- Prediction endpoint: `POST http://localhost:8000/predict`

### Terminal 2 — Start the React Frontend (`http://localhost:5173`)

```powershell
cd frontend
npm install && npm run dev
```

*(Note on Windows PowerShell: if `npm` is blocked by execution policy for `npm.ps1`, run `npm.cmd install` and `npm.cmd run dev`, or use Command Prompt.)*

Open `http://localhost:5173` in your browser, adjust passenger profile dropdowns and sliders, and click **Predict Satisfaction**.

## Model Comparison Results

Evaluated on an 80/20 stratified train/test split (`103,904` train / `25,976` test rows) using `StandardScaler` fit strictly on the training set (`RANDOM_STATE = 42`):

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1 Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Winner)** | **0.9758** | **0.9656** | **+0.0102** | **0.9744** | **0.9457** | **0.9598** | **0.9956** |
| Random Forest | 0.9748 | 0.9600 | +0.0148 | 0.9667 | 0.9404 | 0.9533 | 0.9936 |
| Decision Tree | 0.9549 | 0.9515 | +0.0035 | 0.9620 | 0.9249 | 0.9431 | 0.9890 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

**Winner:** **XGBoost** achieved the highest test accuracy (`96.56%`), F1 score (`0.9598`), and ROC-AUC (`0.9956`) with a minimal `+0.0102` train-test accuracy gap, indicating strong generalization without overfitting or underfitting.

## Top Satisfaction Drivers (Step 11)

Digital touchpoints and travel context dominate passenger satisfaction across both **XGBoost** and **Random Forest**. **Online Boarding** is the #1 driver in both models (`0.2402` in XGBoost, `0.1792` in Random Forest), followed closely by **In-flight Wifi Service** (`0.1325` in XGBoost, `0.1562` in Random Forest) and **Ease of Online Booking**. Cabin tier and trip purpose also exert major influence: **Business Class** passengers (`69.4%` satisfied vs. `18.8%` in Economy) and **Business Travel** (`58.4%` satisfied vs. `10.1%` for Personal travel) strongly separate satisfied travelers from dissatisfied ones, alongside **Customer Type** (Returning passengers at `47.8%` vs. First-time at `24.0%`). Among physical cabin amenities, **In-flight Entertainment**, **Seat Comfort**, **Leg Room Service**, **Check-in Service**, and **Cleanliness** round out the primary predictors.
