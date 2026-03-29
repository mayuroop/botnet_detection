# Botnet Detection System

A machine learning-based web application for detecting botnet traffic using network flow analysis.

## Features

- **Real-time Detection**: Analyze network traffic patterns to identify potential botnet activity
- **Interactive Dashboard**: Visualize detection results with charts and statistics
- **Model Training**: Retrain the detection model with new data
- **Feature Importance Analysis**: Understand which network features are most indicative of botnet behavior

## Technology Stack

- **Backend**: Flask (Python)
- **Machine Learning**: scikit-learn, XGBoost
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, SHAP
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mayuroop/botnet_detection.git
cd botnet_detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Flask application:
```bash
python app.py
```

2. Open your web browser and navigate to `http://localhost:5000`

3. Use the web interface to:
   - View dataset and model statistics
   - Analyze network traffic for botnet detection
   - Train/retrain the detection model
   - Explore feature importance and model explanations

## Project Structure

```
botnet-detection/
├── app.py              # Flask application entry point
├── model/              # Machine learning model components
├── saved_model/        # Trained model artifacts
├── static/             # Static assets (CSS, JS, images)
├── templates/          # HTML templates
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Model Information

The system uses ensemble machine learning techniques to detect botnet traffic based on network flow features. The model analyzes various characteristics such as:
- Packet timing and size distributions
- Flow duration and byte counts
- Protocol-specific patterns
- Connection behavior metrics

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

Built as part of cybersecurity research for botnet detection using machine learning techniques.
