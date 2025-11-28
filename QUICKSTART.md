# Quick Start Guide - New Architecture

## 🎯 What Changed?

Your traffic prediction system now uses **2 PKL files** instead of 7 separate files:

1. **`models/traffic_predictor.pkl`** - All 5 models + preprocessor (single file)
2. **`models/insight_scoring.pkl`** - Insight engine configuration

---

## 🚀 How to Train Models

```bash
# Train models (creates both pkl files automatically)
python src/train_model.py
```

**What happens:**

- ✅ Loads `data/traffic.csv` and `data/pois.csv`
- ✅ Trains 5 RandomForest models (current_speed, free_flow_speed, speed_reduction, congestion_ratio, severity_encoded)
- ✅ Saves everything to `models/traffic_predictor.pkl`
- ✅ Saves insight engine to `models/insight_scoring.pkl`

---

## 🔮 How to Make Predictions

### Option 1: Using predict.py

```bash
# Predict for a specific location
python src/predict.py "YourLocationName"
```

### Option 2: Using Python

```python
from src.predict import TrafficPredictor
import pandas as pd

# Load POI data
pois_df = pd.read_csv('data/pois.csv')

# Initialize predictor
predictor = TrafficPredictor()
predictor.load_models()  # Loads both pkl files

# Make prediction
result = predictor.predict_location("YourLocationName", pois_df)

# Access results
print(result['hourly_forecast'])  # 24-hour forecast
print(result['insights'])         # Area insights
```

---

## 🌐 How to Run API

```bash
# Start FastAPI server
python app.py
```

Then visit: `http://localhost:8000/docs`

**API Endpoints:**

- `GET /` - API information
- `GET /health` - Health check
- `GET /locations` - List all available locations
- `POST /predict` - Get prediction for a location

**Example API Request:**

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"location": "YourLocationName"}'
```

---

## 🧪 How to Test

```bash
# Run comprehensive test suite
python test_new_architecture.py
```

This will:

1. ✅ Train models
2. ✅ Load models from pkl
3. ✅ Make predictions
4. ✅ Verify file structure

---

## 📁 File Structure

```
random_forest/
├── app.py                          # FastAPI application
├── test_new_architecture.py        # Test script
├── data/
│   ├── traffic.csv                 # Traffic data (CSV preferred)
│   └── pois.csv                    # POI/category data (CSV preferred)
├── models/
│   ├── traffic_predictor.pkl       # 🔥 Single file with all 5 models + preprocessor
│   └── insight_scoring.pkl         # 🔥 Insight engine
└── src/
    ├── data_prep.py                # Data preprocessing
    ├── train_model.py              # Model training
    ├── predict.py                  # Prediction logic
    └── insight_engine.py           # Insight generation
```

---

## 📊 What's in traffic_predictor.pkl?

```python
{
    'models': {
        'current_speed': RandomForestRegressor,
        'free_flow_speed': RandomForestRegressor,
        'speed_reduction': RandomForestRegressor,
        'congestion_ratio': RandomForestRegressor,
        'severity_encoded': RandomForestRegressor
    },
    'scaler': StandardScaler,           # Fitted on training data
    'location_encoder': LabelEncoder,   # Fitted location names
    'frc_encoder': LabelEncoder,        # Fitted FRC values
    'poi_columns': [...],               # List of POI category names
    'poi_min_max': {...},               # Min/max values for normalization
    'feature_column_order': [...],      # Feature order for prediction
    'target_columns': [...],            # Target names
    'is_fitted': True
}
```

---

## 🎓 Common Issues

### Issue 1: "Model file not found"

**Solution:** Run `python src/train_model.py` first to generate the pkl files.

### Issue 2: "Location not found"

**Solution:** Check available locations with:

```python
import pandas as pd
pois_df = pd.read_csv('data/pois.csv')
print(pois_df['location_name'].unique())
```

### Issue 3: CSV encoding errors

**Solution:** The code automatically falls back to Excel if CSV fails. Ensure you have `openpyxl` installed:

```bash
pip install openpyxl
```

---

## 🔄 Migration from Old Architecture

If you have old model files (7 separate files), simply:

1. Delete old files (optional):

   ```bash
   rm models/preprocessor.pkl
   rm models/models_meta.json
   rm models/rf_*.pkl
   ```

2. Re-train with new architecture:
   ```bash
   python src/train_model.py
   ```

---

## ✅ Benefits

1. **Simplicity**: 2 files instead of 7
2. **Atomicity**: All models/preprocessor are always in sync
3. **Portability**: Easy to share (just copy 2 files)
4. **Deployment**: Simpler deployment process

---

## 📞 Support

Check the detailed migration guide in `MIGRATION_SUMMARY.md` for more information.

---

**Status**: ✅ Ready to use!
