import React, { useState } from 'react';
import IncidentReportForm from './components/IncidentReportForm';
import PredictionDisplay from './components/PredictionDisplay';
import './App.css';

function App() {
    const [predictedHazardType, setPredictedHazardType] = useState(null);
    const [predictedProductCategory, setPredictedProductCategory] = useState(null);
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState(null);

    const handlePredictionReceived = (data) => {
        setPredictedHazardType(data.predicted_hazard_type);
        setPredictedProductCategory(data.predicted_product_category);
        setError(null);
    };

    const handleApiError = (errorMessage) => {
        setError(errorMessage);
        setPredictedHazardType(null);
        setPredictedProductCategory(null);
    };

    return (
        <div className="app">
            <header className="app-header">
                <h1>Incident Reporting System</h1>
            </header>

            <main className="app-main">
                <div className="form-container">
                    <h2>Report an Incident</h2>
                    <IncidentReportForm
                        onPredictionReceived={handlePredictionReceived}
                        onApiError={handleApiError}
                        setLoading={setIsLoading}
                    />
                </div>

                <div className="results-container">
                    {isLoading && (
                        <div className="loading">
                            <p>Loading prediction...</p>
                        </div>
                    )}

                    {error && (
                        <div className="error-message">
                            <p>{error}</p>
                        </div>
                    )}

                    <PredictionDisplay
                        hazardType={predictedHazardType}
                        productCategory={predictedProductCategory}
                    />
                </div>
            </main>
        </div>
    );
}

export default App; 