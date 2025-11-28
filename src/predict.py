"""
Prediction module for making traffic predictions for locations.
"""

import pandas as pd
import numpy as np
import joblib
import logging
import json
from pathlib import Path

try:
    from .data_prep import DataPreprocessor
    from .insight_engine import InsightEngine
except ImportError:
    from data_prep import DataPreprocessor
    from insight_engine import InsightEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrafficPredictor:
    """Main prediction class for traffic severity and speed."""
    
    def __init__(self, model_dir=None):
        # If no model_dir provided, use the parent directory's models folder
        if model_dir is None:
            project_root = Path(__file__).parent.parent
            model_dir = str(project_root / 'models')
        
        self.model_dir = model_dir
        self.preprocessor = DataPreprocessor()
        self.models = {}
        self.insight_engine = InsightEngine()
        self.target_columns = []
        self.is_loaded = False
    
    def load_models(self):
        """Load trained models and preprocessor from single pkl."""
        if self.is_loaded:
            return
        
        logger.info("🔄 Loading models and preprocessor...")
        
        model_path = Path(self.model_dir) / 'traffic_predictor.pkl'
        logger.info(f"   Looking for models at: {model_path.absolute()}")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path.absolute()}")
        
        model_data = joblib.load(model_path)
        
        self.models = model_data['models']
        self.target_columns = model_data.get('target_columns', list(self.models.keys()))
        
        poi_importance = model_data.get('poi_importance', {})
        self.insight_engine = InsightEngine(poi_importance=poi_importance)
        
        preprocessor_state = {
            'scaler': model_data['scaler'],
            'location_encoder': model_data['location_encoder'],
            'frc_encoder': model_data['frc_encoder'],
            'poi_columns': model_data['poi_columns'],
            'poi_min_max': model_data.get('poi_min_max', {}),
            'feature_column_order': model_data.get('feature_column_order', []),
            'is_fitted': model_data.get('is_fitted', True)
        }
        self.preprocessor.set_preprocessor_state(preprocessor_state)
        
        self.is_loaded = True
        logger.info(f"✅ Models + POI importance loaded")
        logger.info(f"   Targets: {self.target_columns}")
        
        insight_path = Path(self.model_dir) / 'insight_scoring.pkl'
        if insight_path.exists():
            self.insight_engine.load_insight_engine(str(insight_path))
        else:
            logger.info("   Using default insight engine (insight_scoring.pkl not found)")
    
    def predict_hourly_traffic(self, location_name, pois_df, hours=range(6, 24)):  # ✅ FIX 4: Changed default
        """
        Predict traffic for a location across specified hours.
        
        Args:
            location_name: Name of the location
            pois_df: POI DataFrame
            hours: List of hours to predict (default: 6-23)
            
        Returns:
            List of dictionaries with hourly predictions
        """
        if not self.is_loaded:
            self.load_models()
        
        location_data = pois_df[pois_df['location_name'] == location_name]
        
        if len(location_data) == 0:
            raise ValueError(f"Location '{location_name}' not found in POI dataset")
        
        poi_raw = {}
        poi_normalized = {}
        for col in self.preprocessor.poi_columns:
            if col in location_data.columns:
                raw_value = float(location_data[col].values[0])
            else:
                raw_value = 0.0
            
            poi_raw[col] = raw_value
            
            if col in self.preprocessor.poi_min_max:
                min_val = self.preprocessor.poi_min_max[col]['min']
                max_val = self.preprocessor.poi_min_max[col]['max']
                if max_val > min_val:
                    normalized_value = (raw_value - min_val) / (max_val - min_val)
                else:
                    normalized_value = 0.0
            else:
                normalized_value = raw_value
            
            poi_normalized[f'{col}_normalized'] = normalized_value
        
        try:
            location_encoded = self.preprocessor.location_encoder.transform([location_name])[0]
        except ValueError:
            logger.warning(f"Location '{location_name}' not in training data, using default")
            location_encoded = 0
        
        predictions = []
        
        total_poi = sum(poi_raw.values())
        diversity = sum(1 for p in poi_raw.values() if p > 0)
        
        feature_order = getattr(self.preprocessor, 'feature_column_order', [])
        frc_cols = [col for col in feature_order if col.startswith('frc_')]
        
        for hour in hours:
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)
            
            feature_values = {
                'location_encoded': location_encoded,
                'hour': hour,
                'hour_sin': hour_sin,
                'hour_cos': hour_cos,
                'total_poi_count': total_poi,
                'poi_diversity': diversity
            }
            feature_values.update(poi_normalized)
            for frc_col in frc_cols:
                feature_values.setdefault(frc_col, 0.0)
            
            if feature_order:
                ordered = [feature_values.get(col, 0.0) for col in feature_order]
            else:
                ordered = list(feature_values.values())
            
            X = np.array(ordered).reshape(1, -1)
            X_scaled = self.preprocessor.scaler.transform(X)
            
            current_speed = self._predict_target('current_speed', X_scaled)
            free_flow_speed = self._predict_target('free_flow_speed', X_scaled)
            speed_reduction = self._predict_target('speed_reduction', X_scaled)
            congestion_ratio = self._predict_target('congestion_ratio', X_scaled)
            severity_encoded = self._predict_target('severity_encoded', X_scaled)
            
            severity_mapping = {
                0: 'LOW', 1: 'MODERATE', 2: 'HIGH', 
                3: 'SEVERE', 4: 'CLOSED', -1: 'UNKNOWN'
            }
            severity_int = int(np.clip(round(severity_encoded), -1, 4))
            severity = severity_mapping.get(severity_int, 'UNKNOWN')
            
            prediction = {
                'hour': int(hour),
                'severity': severity,
                'severity_encoded': float(severity_encoded),
                'current_speed': round(float(current_speed), 2),
                'free_flow_speed': round(float(free_flow_speed), 2),
                'speed_reduction': round(float(speed_reduction), 3),
                'congestion_ratio': round(float(congestion_ratio), 3)
            }
            
            predictions.append(prediction)
        
        return predictions
    
    def predict_location(self, location_name, pois_df):
        """
        Complete prediction with comprehensive insights.
        
        Args:
            location_name: Name of the location
            pois_df: POI DataFrame
            
        Returns:
            Dictionary with hourly forecast and comprehensive insights
        """
        logger.info(f"🎯 Predicting traffic for location: {location_name}")
        
        # ✅ FIX 4: Predict 18-hour traffic (6 AM to 11 PM)
        hourly_forecast = self.predict_hourly_traffic(location_name, pois_df, hours=range(6, 24))
        
        comprehensive_insights = self.insight_engine.generate_insights(
            location_name, pois_df, hourly_forecast
        )
        
        logger.info(f"✅ Prediction complete: {comprehensive_insights['zone_classification']['primary']}")
        
        return {
            'location': location_name,
            'hourly_forecast': hourly_forecast,
            'insights': comprehensive_insights
        }
    
    def _predict_target(self, target_name, X_scaled):
        """Helper to run inference for a specific target."""
        if target_name not in self.models:
            raise ValueError(f"Model for target '{target_name}' is not loaded.")
        return self.models[target_name].predict(X_scaled)[0]


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <location_name>")
        print("\nExample:")
        print("  python src/predict.py 'Koregaon Park, Pune, Maharashtra'")
        sys.exit(1)
    
    location_name = sys.argv[1]
    
    pois_df = pd.read_csv('data/pois.csv')
    
    predictor = TrafficPredictor()
    predictor.load_models()
    
    result = predictor.predict_location(location_name, pois_df)
    
    print("\n" + "="*80)
    print(f"📍 TRAFFIC PREDICTION FOR: {result['location']}")
    print("="*80)
    
    zone = result['insights']['zone_classification']
    print(f"\n{zone['vibe']}")
    print(f"Zone Type: {zone['primary']}")
    print(f"Category: {zone['sub_category']}")
    
    print(f"\n📊 Summary:")
    print(f"  {result['insights']['summary']}")
    
    lifestyle = result['insights']['lifestyle_insights']
    print(f"\n✨ Best For:")
    for item in lifestyle['best_for'][:3]:
        print(f"  {item}")
    
    print(f"\n⏰ Ideal Times:")
    for time in lifestyle['ideal_times']:
        print(f"  {time}")
    
    scores = result['insights']['scores']
    print(f"\n🎯 Scores (0-10 scale):")
    print(f"  Walkability: {scores['walkability_score']}")
    print(f"  Parking Ease: {scores['parking_ease_score']}")
    print(f"  Family Friendly: {scores['family_friendliness']}")
    print(f"  Nightlife: {scores['nightlife_score']}")
    
    traffic = result['insights']['traffic_stats']
    print(f"\n🚗 Traffic Stats:")
    print(f"  Morning Congestion: {traffic['morning_congestion']:.0%}")
    print(f"  Evening Congestion: {traffic['evening_congestion']:.0%}")
    print(f"  Average Speed Reduction: {traffic['avg_speed_reduction']:.1f}%")
    
    # ✅ Show 18-hour forecast (not 24)
    print(f"\n📅 Hourly Forecast (6 AM - 11 PM):")
    for pred in result['hourly_forecast'][::3]:  # Show every 3rd hour
        print(f"  {pred['hour']:02d}:00 - {pred['severity']:8s} | Speed: {pred['current_speed']:.0f} km/h | Congestion: {pred['congestion_ratio']:.0%}")
    
    output_file = 'prediction_result.json'
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n💾 Full results saved to: {output_file}")
    print("="*80 + "\n")

