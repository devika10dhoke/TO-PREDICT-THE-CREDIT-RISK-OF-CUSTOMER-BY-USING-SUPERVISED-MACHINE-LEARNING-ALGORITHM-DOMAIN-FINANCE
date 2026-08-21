# Credit Risk Prediction Engine

A supervised machine learning system designed to predict customer loan default probabilities with REST API integration and an interactive dashboard.

## Tech Stack
- **Frontend**: HTML5, Tailwind CSS, Native Fetch API
- **Backend**: Python, FastAPI, Pydantic, Scikit-Learn, XGBoost

## Key Engineered Ratios
- **Debt-to-Income (DTI)**: Total Monthly Debt / Gross Monthly Income
- **Credit Utilization**: Total Outstanding Balance / Total Credit Limit

## Quickstart

### Run Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Run Frontend
Open `frontend/index.html` directly in a browser, or serve it via Python:
```bash
cd frontend
python -m http.server 3000
```
