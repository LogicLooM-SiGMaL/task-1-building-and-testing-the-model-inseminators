from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models import IncidentReport
from typing import Dict

app = FastAPI(title="Incident Report Prediction API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def predict_hazard_type(description: str) -> str:
    description = description.lower()
    if any(word in description for word in ["fire", "smoke"]):
        return "Fire"
    elif any(word in description for word in ["leak", "spill"]) and "chemical" in description:
        return "Chemical Spill"
    elif any(word in description for word in ["structure", "collapse", "crack"]):
        return "Structural Damage"
    elif any(word in description for word in ["injury", "medical", "ambulance"]):
        return "Medical Emergency"
    elif any(word in description for word in ["unauthorized", "breach", "security"]):
        return "Security Breach"
    return "Other"

def predict_product_category(description: str) -> str:
    description = description.lower()
    if any(word in description for word in ["machine", "equipment", "tool"]):
        return "Machinery"
    elif any(word in description for word in ["building", "concrete", "steel", "window"]):
        return "Building Materials"
    elif any(word in description for word in ["chemical", "solvent", "acid"]):
        return "Chemicals"
    elif any(word in description for word in ["server", "computer", "electronic", "device"]):
        return "Electronics"
    elif any(word in description for word in ["vehicle", "car", "truck", "forklift"]):
        return "Vehicles"
    elif any(word in description for word in ["desk", "chair", "stationery"]):
        return "Office Supplies"
    return "N/A"

@app.post("/predict")
async def predict_incident(incident: IncidentReport) -> Dict[str, str]:
    try:
        predicted_hazard_type = predict_hazard_type(incident.incident_description)
        predicted_product_category = predict_product_category(incident.incident_description)
        
        return {
            "predicted_hazard_type": predicted_hazard_type,
            "predicted_product_category": predicted_product_category
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error during prediction process")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 