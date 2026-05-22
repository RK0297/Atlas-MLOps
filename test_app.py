from fastapi.testclient import TestClient
from app import app

# Initialize the TestClient wrapper around our FastAPI application instance
client = TestClient(app)

def test_health_check():
    """Ensure the root API endpoint responds with a healthy status code."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "Atlas-MLOps Credit API"}

def test_prediction_valid_payload():
    """Verify that a standard valid payload clears the validation gate and returns a prediction."""
    payload = {
        "limit_bal": 50000.0,
        "age": 25,
        "pay_0": 0,
        "pay_2": 0,
        "pay_4": 0,          # Added to match the required fields in app.py
        "max_delay": 0,
        "times_late": 0,
        "util_ratio": 0.45,
        "avg_pay_amt": 2500.0,
        "avg_bill_amt": 12000.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "prediction" in data
    assert "default_probability" in data
    assert data["outcome"] in ["Default", "No Default"]

def test_prediction_invalid_payload():
    """Ensure the Pydantic data validation layer catches invalid data types before reaching the model."""
    invalid_payload = {
        "limit_bal": "this_should_be_a_float_not_a_string",
        "age": 25
    }
    response = client.post("/predict", json=invalid_payload)
    # Pydantic should block this and return a 422 Unprocessable Entity status code
    assert response.status_code == 422