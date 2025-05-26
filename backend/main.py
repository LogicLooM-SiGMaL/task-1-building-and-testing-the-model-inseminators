from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models import IncidentReport
from typing import Dict
import os
import joblib
import pandas as pd

app = FastAPI(title="Incident Report Prediction API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and label encoders
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
model_path = os.path.join(parent_dir, "best_pipeline.joblib")
label_encoders_path = os.path.join(parent_dir, "label_encoders.joblib")

try:
    pipeline = joblib.load(model_path)
    label_encoders = joblib.load(label_encoders_path)
    print("Model and label encoders loaded successfully!")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    pipeline = None
    label_encoders = None

@app.post("/predict")
async def predict_incident(incident: IncidentReport) -> Dict[str, str]:
    if pipeline is None or label_encoders is None:
        raise HTTPException(status_code=500, detail="Model not loaded properly")
    
    try:
        # Create a DataFrame with the input data
        input_data = pd.DataFrame({
            'title and report text': [incident.incident_description]
        })
        
        # Make prediction using the pipeline
        predictions = pipeline.predict(input_data)
        
        # Convert predictions back to original labels
        hazard_type = label_encoders['hazard-type'].inverse_transform(predictions[:, 0])[0]
        product_category = label_encoders['product-category'].inverse_transform(predictions[:, 1])[0]
        
        return {
            "predicted_hazard_type": hazard_type,
            "predicted_product_category": product_category
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction process: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 