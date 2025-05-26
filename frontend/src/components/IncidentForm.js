import React, { useState } from 'react';
import axios from 'axios';
import './IncidentForm.css';

const IncidentForm = () => {
  const [description, setDescription] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const response = await axios.post('http://localhost:8000/predict', {
        incident_description: description
      });
      setPrediction(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'An error occurred while making the prediction');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="incident-form-container">
      <h2>Incident Report Prediction</h2>
      <form onSubmit={handleSubmit} className="incident-form">
        <div className="form-group">
          <label htmlFor="description">Incident Description:</label>
          <textarea
            id="description"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Enter the incident description..."
            rows="4"
            required
          />
        </div>
        <button type="submit" disabled={loading || !description.trim()}>
          {loading ? 'Predicting...' : 'Predict'}
        </button>
      </form>

      {error && (
        <div className="error-message">
          {error}
        </div>
      )}

      {prediction && (
        <div className="prediction-results">
          <h3>Prediction Results:</h3>
          <div className="result-item">
            <strong>Hazard Type:</strong> {prediction.predicted_hazard_type}
          </div>
          <div className="result-item">
            <strong>Product Category:</strong> {prediction.predicted_product_category}
          </div>
        </div>
      )}
    </div>
  );
};

export default IncidentForm; 