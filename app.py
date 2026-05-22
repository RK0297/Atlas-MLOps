from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

# 1. Initialize FastAPI Application
app = FastAPI(
    title="Atlas Credit Default Prediction API",
    description="Production API endpoint to predict credit card payment defaults.",
    version="1.0.0"
)

# 2. Load the Serialized Model Artifact at Startup
try:
    model = joblib.load("xgboost_model.joblib")
    print("Model loaded successfully into API memory.")
except Exception as e:
    raise RuntimeError(f"Failed to load model artifact: {str(e)}")

# 3. Define Data Validation Schema via Pydantic
# NOTE: Update these fields to match the exact input features your model uses!
class CreditApplication(BaseModel):
    limit_bal: float
    age: int
    pay_0: int
    pay_2: int
    pay_4: int
    max_delay: int
    times_late: int
    util_ratio: float
    avg_pay_amt: float
    avg_bill_amt: float

# 4. Root Endpoint (Health Check)
@app.get("/")
def read_root():
    return {"status": "healthy", "service": "Atlas-MLOps Credit API"}

# 5. Prediction Inference Endpoint
@app.post("/predict")
def predict_default(payload: CreditApplication):
    try:
        # 1. Convert incoming JSON payload to a base dictionary
        input_dict = payload.model_dump()
        
        # 2. Automatically discover what features the model expects
        # This extracts the exact 32 features in their correct training order
        expected_features = model.feature_names_in_
        
        # 3. Dynamically build the feature map
        full_features = {}
        for feature in expected_features:
            if feature in input_dict:
                full_features[feature] = input_dict[feature]
            elif feature == "total_delay_months":
                # Handle your specific engineered feature safely
                full_features[feature] = input_dict.get("pay_0", 0) + input_dict.get("pay_2", 0)
            else:
                # Dynamically fill any other missing or engineered columns with a safe default
                full_features[feature] = 0
                
        # 4. Convert the mapped features to a DataFrame with the exact expected structure
        input_data = pd.DataFrame([full_features])[expected_features]
        
        # 5. Run inference
        prediction = int(model.predict(input_data)[0])
        probability = float(model.predict_proba(input_data)[0][1])
        
        return {
            "prediction": prediction,
            "default_probability": round(probability, 4),
            "outcome": "Default" if prediction == 1 else "No Default"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Engine Error: {str(e)}")