# Traffic Severity Prediction System

A complete Python project that predicts hourly traffic severity for any location using POI (Points of Interest) and past traffic data. The system generates urban insights such as quiet zone score, nightlife score, walkability score, and identifies area types.

## 📋 Features

- **Traffic Prediction**: Predict hourly severity, current speed, free-flow speed, congestion ratio, and speed reduction for any location
- **24-Hour Forecast**: Generate complete daily traffic patterns
- **Urban Insights**: Compute quiet score, nightlife score, and walkability score
- **Area Classification**: Identify neighborhood types (Quiet Residential Zone, Balanced Neighborhood, Hyper-Active Hub, etc.)
- **REST API**: FastAPI endpoint for easy integration

## 📂 Project Structure

```
/project
  ├─ data/
  │   ├─ traffic.csv     # Hourly traffic dataset (CSV or Excel)
  │   └─ pois.csv       # Points of interest dataset (CSV or Excel)
  ├─ models/
  │   ├─ rf_current_speed.pkl
  │   ├─ rf_free_flow_speed.pkl
  │   ├─ rf_speed_reduction.pkl
  │   ├─ rf_congestion_ratio.pkl
  │   ├─ rf_severity_encoded.pkl
  │   ├─ models_meta.json     # Target-to-model mapping
  │   └─ preprocessor.pkl     # Preprocessor objects
  ├─ src/
  │   ├─ data_prep.py         # Data loading and preprocessing
  │   ├─ train_model.py       # Model training
  │   ├─ predict.py           # Prediction module
  │   └─ insight_engine.py    # Insight generation
  ├─ app.py                   # FastAPI application
  ├─ README.md
  └─ requirements.txt
```

## 🚀 Installation

1. **Clone or navigate to the project directory:**

   ```bash
   cd random_forest
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your data:**
   - Option A: Use sample data generator (for testing):
     ```bash
     python generate_sample_data.py
     ```
   - Option B: Place your own `traffic.csv` and `pois.csv` in the `data/` directory

## 📊 Data Format

### traffic.csv / traffic.xlsx

Required columns:

- `timestamp`: Timestamp of the record
- `location_name`: Name of the location
- `latitude`, `longitude`: Coordinates
- `hour`: Hour of day (0-23)
- `severity`: Traffic severity (LOW, MODERATE, HIGH, SEVERE, CLOSED)
- `congestion_ratio`: Congestion ratio (0-1)
- `speed_reduction`: Speed reduction factor
- `current_speed`: Current speed in km/h
- `free_flow_speed`: Free flow speed in km/h
- `road_closure`: Road closure indicator
- `current_travel_time`: Current travel time
- `free_flow_travel_time`: Free flow travel time
- `confidence`: Prediction confidence
- `frc`: Functional road class

### pois.csv / pois.xlsx

Required columns:

- `location_name`: Name of the location
- Plus 20 category score columns (e.g., RESTAURANT, RETAIL, OFFICE, RESIDENTIAL, HOTEL, HEALTHCARE, EDUCATION, ENTERTAINMENT, TRANSPORT, PARK, INDUSTRIAL, etc.)

## 🎯 Quick Start

1. **Generate sample data (optional, for testing):**

   ```bash
   python generate_sample_data.py
   ```

2. **Train the models:**

   ```bash
   python -m src.train_model
   ```

3. **Start the API server:**

   ```bash
   python app.py
   ```

4. **Test the API:**
   ```bash
   curl -X POST "http://localhost:8000/predict" \
        -H "Content-Type: application/json" \
        -d '{"location": "Location_1"}'
   ```

## 🎯 Usage

### 1. Train Models

Train the RandomForest models on your data:

```bash
python -m src.train_model
```

This will:

- Load and merge traffic and POI data
- Perform feature engineering
- Train five RandomForest regressors (current speed, free-flow speed, speed reduction, congestion ratio, severity encoding)
- Save all trained models plus preprocessing artifacts to `models/`

### 2. Make Predictions (Command Line)

```bash
python -m src.predict <location_name>
```

Example:

```bash
python -m src.predict "Baner"
```

### 3. Start FastAPI Server

```bash
python app.py
```

Or using uvicorn directly:

```bash
uvicorn app:app --reload
```

The API will be available at `http://localhost:8000`

### 4. Use the API

**Health Check:**

```bash
curl http://localhost:8000/health
```

**List Available Locations:**

```bash
curl http://localhost:8000/locations
```

**Make Prediction:**

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"location": "Baner"}'
```

**Response Format:**

```json
{
  "hourly_forecast": [
    {
      "hour": 0,
      "severity": "LOW",
      "severity_encoded": 0.1,
      "current_speed": 45.2,
      "free_flow_speed": 59.7,
      "speed_reduction": 0.15,
      "congestion_ratio": 0.15
    },
    ...
  ],
  "insights": {
    "quiet_score": 0.75,
    "nightlife_score": 0.45,
    "walkability_score": 0.68,
    "area_type": "Balanced Neighborhood",
    "summary": "This balanced neighborhood shows calm mornings with quiet evenings maintaining a peaceful atmosphere."
  }
}
```

## 🔧 Technical Details

### Feature Engineering

- **Cyclical Hour Encoding**: `sin(2π * hour / 24)` and `cos(2π * hour / 24)`
- **One-Hot Encoding**: FRC (Functional Road Class)
- **POI Normalization**: Min-max normalization of POI category scores
- **Derived Features**:
  - `total_poi_count`: Sum of all POI scores
  - `poi_diversity`: Count of categories with value > 0

### Models

For each target (`current_speed`, `free_flow_speed`, `speed_reduction`, `congestion_ratio`, `severity_encoded`) the system trains an independent **RandomForestRegressor** with:

- n_estimators: 100
- max_depth: 15
- min_samples_split: 5
- min_samples_leaf: 2

### Insight Formulas

- **Quiet Score**: `RESIDENTIAL + PARK - congestion_ratio`
- **Nightlife Score**: `ENTERTAINMENT + RESTAURANT + congestion_ratio (evening)`
- **Walkability Score**: `RESIDENTIAL + PARK - speed_reduction`

### Area Type Classification

- **Quiet Residential Zone**: High quiet_score (>0.6)
- **Hyper-Active Hub**: High nightlife_score (>0.7)
- **Industrial Zone**: High INDUSTRIAL + TRANSPORT scores
- **Commercial Zone**: High RETAIL + OFFICE scores
- **Balanced Neighborhood**: Moderate scores (0.3-0.6)
- **Mixed-Use Area**: Default classification

## 🛠️ Development

### Project Modules

- **data_prep.py**: Handles data loading, merging, and feature engineering
- **train_model.py**: Trains and evaluates RandomForest models
- **predict.py**: Makes predictions for locations
- **insight_engine.py**: Generates urban insights and area classifications
- **app.py**: FastAPI REST API server

## 📝 Notes

- Ensure your data files are properly formatted before training
- Models must be trained before making predictions
- The system handles missing locations gracefully with appropriate error messages
- All predictions are logged for debugging purposes

## 🧪 Testing

Run the setup test script to verify everything is configured correctly:

```bash
python test_setup.py
```

This will check:

- All modules can be imported
- Data files exist and have correct format
- Models are trained and available

## 🐛 Troubleshooting

1. **Model not found error**: Run `python -m src.train_model` first
2. **Location not found**: Check available locations with `/locations` endpoint
3. **Import errors**: Ensure you're in the project root directory and dependencies are installed
4. **Data format errors**: Verify your CSV files match the expected format (see Data Format section)

## 📄 License

This project is provided as-is for educational and development purposes.
