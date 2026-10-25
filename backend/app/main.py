import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
# TODO: Import joblib for loading the serialized model
# TODO: Import numpy for input vector construction
from app.schemas import PredictionRequest, PredictionResponse

app = FastAPI(title="Real Estate Predictor - Initialise Model Server")

# Configure CORS for React frontend on port 5174
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
metadata = None

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.joblib")
METADATA_PATH = os.path.join(ARTIFACTS_DIR, "model_metadata.json")

def load_model_artifacts():
    global model, metadata
    # TODO: Write code to load the model (using joblib.load) and the metadata JSON
    # Assign them to the global variables 'model' and 'metadata'.
    # If successful, print a success message.
    # If files don't exist, log a warning (that is expected before training).
    pass

@app.on_event("startup")
def startup_event():
    load_model_artifacts()

@app.get("/api/model-info")
def get_model_info():
    # Reload model if the user trains it after startup
    if model is None:
        load_model_artifacts()
        
    if model is not None and metadata is not None:
        return {
            "status": "loaded",
            "metrics": metadata.get("metrics", {}),
            "locations": metadata.get("locations", []),
            "features_count": len(metadata.get("features", [])),
            "intercept": metadata.get("intercept", 0.0),
            "coefficients": metadata.get("coefficients", {}),
            "is_mock": False
        }
    else:
        # Before the model is trained, return "not_trained" state.
        # We provide some default locations so the frontend dropdown has options.
        return {
            "status": "not_trained",
            "message": "Model artifacts not found. Run train.py or the Jupyter notebook to train and export the model.",
            "locations": ["Indiranagar", "1st Phase JP Nagar", "Whitefield", "Yelahanka", "Electronic City", "Thanisandra", "Kanakpura Road", "Sarjapur Road"],
            "is_mock": True
        }

@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    global model, metadata
    
    # Reload model if the user has trained it since server start
    if model is None:
        load_model_artifacts()
        
    # TODO: Implement prediction using the loaded machine learning model
    # Check if 'model' and 'metadata' are loaded. If so, build the features vector,
    # perform one-hot encoding for the selected location, and run model.predict().
    # Compute the formula breakdown contributions (e.g. sqft_contribution = sqft * coefficient).
    # Then, return the real PredictionResponse.
    
    # FOR NOW: Serving a mock/placeholder prediction so the connection works out-of-the-box.
    # Once the TODO is implemented, this block will only run as a fallback if the model is missing.
    if model is not None and metadata is not None:
        # Put your prediction logic here!
        pass
        
    # --- START MOCK/PLACEHOLDER PREDICTION ENGINE ---
    # Delete/replace this once your model is connected
    loc_factors = {
        "Indiranagar": 80.0,
        "1st Phase JP Nagar": 45.0,
        "Whitefield": 20.0,
        "Yelahanka": 15.0,
        "Electronic City": -5.0,
        "Thanisandra": 0.0,
        "Kanakpura Road": 5.0,
        "Sarjapur Road": 10.0
    }
    loc_factor = loc_factors.get(request.location, 0.0)
    predicted_price = 10.0 + (request.total_sqft * 0.06) + (request.bhk * 10.0) + (request.bath * 8.0) + loc_factor
    predicted_price = max(10.0, predicted_price)
    
    formula_breakdown = {
        "intercept": 10.0,
        "sqft_contribution": request.total_sqft * 0.06,
        "bath_contribution": request.bath * 8.0,
        "bhk_contribution": request.bhk * 10.0,
        "location_contribution": loc_factor,
        "sqft_coeff": 0.06,
        "bath_coeff": 8.0,
        "bhk_coeff": 10.0,
        "location_coeff": loc_factor
    }
    
    return PredictionResponse(
        predicted_price=float(predicted_price),
        formula_breakdown=formula_breakdown,
        is_mock=True
    )
    # --- END MOCK/PLACEHOLDER PREDICTION ENGINE ---

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8001, reload=True)
