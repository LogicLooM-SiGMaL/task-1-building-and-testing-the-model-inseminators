import React, { useState } from 'react';
import axios from 'axios';

const IncidentReportForm = ({ onPredictionReceived, onApiError, setLoading }) => {
    const [formData, setFormData] = useState({
        incident_description: '',
        location: '',
        timestamp: new Date().toISOString().slice(0, 16),
        reporter_name: '',
        contact_info: ''
    });

    const handleChange = (e) => {
        const { name, value } = e.target;
        setFormData(prevState => ({
            ...prevState,
            [name]: value
        }));
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        
        // Basic validation
        if (!formData.incident_description.trim() || !formData.location.trim()) {
            alert('Please fill in all required fields');
            return;
        }

        try {
            setLoading(true);
            const response = await axios.post('http://localhost:8000/predict', formData);
            onPredictionReceived(response.data);
            
            // Clear form after successful submission
            setFormData({
                incident_description: '',
                location: '',
                timestamp: new Date().toISOString().slice(0, 16),
                reporter_name: '',
                contact_info: ''
            });
        } catch (error) {
            onApiError(error.response?.data?.detail || 'Error submitting incident report');
        } finally {
            setLoading(false);
        }
    };

    return (
        <form onSubmit={handleSubmit} className="incident-form">
            <div className="form-group">
                <label htmlFor="incident_description">Incident Description *</label>
                <textarea
                    id="incident_description"
                    name="incident_description"
                    value={formData.incident_description}
                    onChange={handleChange}
                    required
                    rows="4"
                    placeholder="Please provide a detailed description of the incident..."
                />
            </div>

            <div className="form-group">
                <label htmlFor="location">Location *</label>
                <input
                    type="text"
                    id="location"
                    name="location"
                    value={formData.location}
                    onChange={handleChange}
                    required
                    placeholder="Where did the incident occur?"
                />
            </div>

            <div className="form-group">
                <label htmlFor="timestamp">Timestamp *</label>
                <input
                    type="datetime-local"
                    id="timestamp"
                    name="timestamp"
                    value={formData.timestamp}
                    onChange={handleChange}
                    required
                />
            </div>

            <div className="form-group">
                <label htmlFor="reporter_name">Reporter Name</label>
                <input
                    type="text"
                    id="reporter_name"
                    name="reporter_name"
                    value={formData.reporter_name}
                    onChange={handleChange}
                    placeholder="Your name (optional)"
                />
            </div>

            <div className="form-group">
                <label htmlFor="contact_info">Contact Information</label>
                <input
                    type="text"
                    id="contact_info"
                    name="contact_info"
                    value={formData.contact_info}
                    onChange={handleChange}
                    placeholder="Email or phone number (optional)"
                />
            </div>

            <button type="submit" className="submit-button">
                Submit Report
            </button>
        </form>
    );
};

export default IncidentReportForm; 