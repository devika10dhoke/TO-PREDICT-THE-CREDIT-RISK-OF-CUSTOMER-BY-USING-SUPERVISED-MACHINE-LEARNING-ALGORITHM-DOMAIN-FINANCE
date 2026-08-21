import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

app = FastAPI(
    title="Secure Credit Risk Analytics Engine",
    description="Production-ready credit risk classification API with explainability features.",
    version="1.0.0"
)

# Enable CORS for Frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# 1. Input Payload Schema & Data Validation
# ---------------------------------------------------------
class CreditApplicant(BaseModel):
    age: int = Field(..., ge=18, le=100, example=35)
    income: float = Field(..., gt=0, example=65000.0)
    monthly_debt: float = Field(..., ge=0, example=1200.0)
    credit_score: int = Field(..., ge=300, le=850, example=710)
    outstanding_balance: float = Field(..., ge=0, example=4500.0)
    total_credit_limit: float = Field(..., gt=0, example=15000.0)
    employment_status: str = Field(..., example="Employed")
    housing_type: str = Field(..., example="Own")
    loan_purpose: str = Field(..., example="Debt Consolidation")

# ---------------------------------------------------------
# 2. Pipeline Initialization
# ---------------------------------------------------------
num_cols = ['age', 'income', 'dti_ratio', 'credit_score', 'credit_utilization', 'outstanding_balance']
cat_cols = ['employment_status', 'housing_type', 'loan_purpose']

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols)
])

# Synthetic Dataset for initial model fit
np.random.seed(42)
demo_size = 500
synthetic_df = pd.DataFrame({
    'age': np.random.randint(18, 70, demo_size),
    'income': np.random.uniform(20000, 150000, demo_size),
    'dti_ratio': np.random.uniform(0.05, 0.65, demo_size),
    'credit_score': np.random.randint(300, 850, demo_size),
    'credit_utilization': np.random.uniform(0.01, 0.95, demo_size),
    'outstanding_balance': np.random.uniform(500, 50000, demo_size),
    'employment_status': np.random.choice(['Employed', 'Self-Employed', 'Unemployed'], demo_size),
    'housing_type': np.random.choice(['Rent', 'Own', 'Mortgaged'], demo_size),
    'loan_purpose': np.random.choice(['Personal', 'Debt Consolidation', 'Home Improvement'], demo_size)
})

synthetic_y = ((synthetic_df['credit_score'] < 580) | (synthetic_df['dti_ratio'] > 0.45)).astype(int)

preprocessor.fit(synthetic_df)
X_trans = preprocessor.transform(synthetic_df)

xgb_model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
xgb_model.fit(X_trans, synthetic_y)

# ---------------------------------------------------------
# 3. Decision API Endpoint
# ---------------------------------------------------------
@app.post("/api/v1/predict-risk")
def predict_credit_risk(applicant: CreditApplicant):
    try:
        # Feature Engineering
        dti_ratio = applicant.monthly_debt / (applicant.income / 12)
        credit_utilization = applicant.outstanding_balance / applicant.total_credit_limit

        input_data = pd.DataFrame([{
            'age': applicant.age,
            'income': applicant.income,
            'dti_ratio': round(dti_ratio, 4),
            'credit_score': applicant.credit_score,
            'credit_utilization': round(credit_utilization, 4),
            'outstanding_balance': applicant.outstanding_balance,
            'employment_status': applicant.employment_status,
            'housing_type': applicant.housing_type,
            'loan_purpose': applicant.loan_purpose
        }])

        processed_input = preprocessor.transform(input_data)
        probability_default = float(xgb_model.predict_proba(processed_input)[0][1])

        if probability_default >= 0.60:
            status_text = "High Risk - REJECTED"
            risk_tier = "Tier C (High Default Probability)"
        elif probability_default >= 0.30:
            status_text = "Moderate Risk - MANUAL REVIEW"
            risk_tier = "Tier B (Requires Secondary Audit)"
        else:
            status_text = "Low Risk - APPROVED"
            risk_tier = "Tier A (Prime Credit Profile)"

        key_drivers = []
        if dti_ratio > 0.43:
            key_drivers.append("High Debt-To-Income Ratio (> 43%)")
        if credit_utilization > 0.50:
            key_drivers.append("High Credit Utilization (> 50%)")
        if applicant.credit_score < 620:
            key_drivers.append("Subprime Credit Score (< 620)")
        if not key_drivers:
            key_drivers.append("Stable income-to-debt relationship and healthy credit history.")

        return {
            "status": status_text,
            "risk_tier": risk_tier,
            "default_probability": round(probability_default, 4),
            "approval_probability": round(1 - probability_default, 4),
            "engineered_metrics": {
                "dti_ratio": round(dti_ratio, 4),
                "credit_utilization": round(credit_utilization, 4)
            },
            "primary_decision_drivers": key_drivers
        }

    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
