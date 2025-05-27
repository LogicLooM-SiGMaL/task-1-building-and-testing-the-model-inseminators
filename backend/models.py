from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class IncidentReport(BaseModel):
    incident_description: str
    location: str
    timestamp: datetime
    reporter_name: Optional[str] = None
    contact_info: Optional[str] = None 