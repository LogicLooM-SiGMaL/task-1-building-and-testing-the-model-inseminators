import React from 'react';

const PredictionDisplay = ({ hazardType, productCategory }) => {
    if (!hazardType && !productCategory) {
        return (
            <div className="prediction-display empty">
                <p>Prediction will appear here after submitting a report.</p>
            </div>
        );
    }

    return (
        <div className="prediction-display">
            <h3>Prediction Results</h3>
            <div className="prediction-item">
                <strong>Predicted Hazard Type:</strong>
                <span className="hazard-type">{hazardType}</span>
            </div>
            <div className="prediction-item">
                <strong>Predicted Product Category:</strong>
                <span className="product-category">{productCategory}</span>
            </div>
        </div>
    );
};

export default PredictionDisplay; 