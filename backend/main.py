from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models import IncidentReport
from typing import Dict
import os
import joblib
import pandas as pd
import sys
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.decomposition import TruncatedSVD

class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, method='kbest', k=1000):
        self.method = method
        self.k = k
        self.selector = None
    
    def fit(self, X, y=None):
        n_features = X.shape[1]
        k = min(self.k, n_features)
        
        if self.method == 'kbest':
            self.selector = SelectKBest(f_classif, k=k)
        elif self.method == 'variance':
            self.selector = VarianceThreshold(threshold=0.01)
        elif self.method == 'svd':
            self.selector = TruncatedSVD(n_components=k)
        
        # For multi-output, use the first target column
        if y is not None and isinstance(y, pd.DataFrame):
            self.selector.fit(X, y.iloc[:, 0])
        else:
            self.selector.fit(X, y)
        return self
    
    def transform(self, X):
        return self.selector.transform(X)

app = FastAPI(title="Incident Report Prediction API")

# Add the current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global variables for model and encoders
pipeline = None
label_encoders = None

def load_model():
    global pipeline, label_encoders
    try:
        # get directory of joblib files
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, "best_pipeline.joblib")
        encoders_path = os.path.join(current_dir, "label_encoders.joblib")
       
        pipeline = joblib.load(model_path)
        label_encoders = joblib.load(encoders_path)
        print("Model and label encoders loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

# Load model on startup
if not load_model():
    print("Warning: Model not loaded properly. The API will return errors until the model is properly loaded.")

@app.post("/predict")
async def predict_incident(incident: IncidentReport) -> Dict[str, str]:
    # Check if model is loaded
    if pipeline is None or label_encoders is None:
        if not load_model():  # Try to load again
            raise HTTPException(
                status_code=500,
                detail="Model not loaded properly. Please ensure model files exist and are accessible."
            )
    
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
        raise HTTPException(
            status_code=500,
            detail=f"Error during prediction process: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 