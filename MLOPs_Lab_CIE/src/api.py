from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI()

# Load model
model = joblib.load("models/best_model.pkl")

# Input schema with validation
class InputData(BaseModel):
    content_length_min: float = Field(..., ge=10, le=180)
    user_tenure_months: int = Field(..., ge=1, le=120)
    is_premium: int = Field(..., ge=0, le=1)
    genre_score: int = Field(..., ge=1, le=10)

# Health endpoint
@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

# Prediction endpoint
@app.post("/estimate")
def estimate(data: InputData):
    try:
        features = np.array([[ 
            data.content_length_min,
            data.user_tenure_months,
            data.is_premium,
            data.genre_score
        ]])

        pred = model.predict(features)[0]

        return {"prediction": float(pred)}
    
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid input")