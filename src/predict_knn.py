"""
KNN Traffic Predictor - Uses pre-trained KNN models
Based on POI similarity and historical traffic patterns
"""

import requests
import pandas as pd
import numpy as np
import urllib.parse
import joblib
import os
import logging
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.insight_generate import InsightEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# TomTom API Configuration
API_KEY = os.getenv('TOMTOM_API_KEY', 'd5TWC3g2TRMlQr6VQvk0h5pfdQGrqCtA')
GEOCODE_BASE_URL = "https://api.tomtom.com/search/2/geocode"
PLACES_API_URL = "https://api.tomtom.com/search/2/nearbySearch/.json"

# Load the traffic data with categories
DATA_PATH = Path(__file__).parent.parent / 'data' / 'traffic_with_categories.csv'


class KNNTrafficPredictor:
    """KNN-based traffic predictor using pre-trained models."""
    
    def __init__(self, api_key=None, model_type='new_severity_logical'):
        """
        Initialize KNN predictor
        
        Args:
            api_key: TomTom API key
            model_type: 'new_severity' or 'new_severity_logical'
        """
        self.api_key = api_key or API_KEY
        self.model_type = model_type
        self.geocode_base_url = GEOCODE_BASE_URL
        self.places_api_url = PLACES_API_URL
        
        # Initialize insight engine
        self.insight_engine = InsightEngine()
        
        # Load traffic data for similarity search
        logger.info(f"Loading traffic data from: {DATA_PATH}")
        self.traffic_df = pd.read_csv(DATA_PATH)
        
        # Get POI columns dynamically
        all_cols = self.traffic_df.columns.tolist()
        
        # Find POI columns (between CAFE_PUB and severity columns)
        try:
            cafe_idx = all_cols.index('CAFE_PUB')
            end_idx = len(all_cols)
            for i, col in enumerate(all_cols):
                if 'severity' in col.lower() or col == 'new_severity_logical':
                    end_idx = i
                    break
            
            self.poi_features = all_cols[cafe_idx:end_idx]
            logger.info(f"✓ Found {len(self.poi_features)} POI features")
            
        except ValueError:
            logger.warning("Could not find CAFE_PUB column, using numeric columns")
            self.poi_features = [
                col for col in all_cols 
                if col not in ['location_name', 'latitude', 'longitude', 
                              'current_speed', 'free_flow_speed', 'severity',
                              'new_severity', 'new_severity_logical', 'hour_label']
                and self.traffic_df[col].dtype in [np.int64, np.float64]
            ]
        
        # Prepare features for similarity search
        self.similarity_features = ['total_pois'] + self.poi_features
        
        # Build KNN models
        self._build_knn_models()
        
        logger.info(f"✅ KNN Predictor initialized ({model_type})")
        logger.info(f"   POI features: {len(self.poi_features)}")
        logger.info(f"   Training locations: {len(self.traffic_df)}")
    
    def _build_knn_models(self):
        """Build KNN models from traffic data."""
        # Prepare similarity features
        X_similarity = self.traffic_df[self.poi_features].fillna(0).values
        
        # Build similarity KNN
        from sklearn.preprocessing import StandardScaler
        self.scaler_similarity = StandardScaler()
        X_scaled = self.scaler_similarity.fit_transform(X_similarity)
        
        self.knn_similarity = NearestNeighbors(n_neighbors=5, metric='cosine')
        self.knn_similarity.fit(X_scaled)
        
        # Build classifier KNN
        from sklearn.neighbors import KNeighborsClassifier
        y = self.traffic_df[self.model_type].values
        
        self.scaler_classifier = StandardScaler()
        X_classifier_scaled = self.scaler_classifier.fit_transform(X_similarity)
        
        self.knn_classifier = KNeighborsClassifier(n_neighbors=5, weights='distance')
        self.knn_classifier.fit(X_classifier_scaled, y)
        
        logger.info("✓ KNN models built successfully")
    
    def get_coordinates_from_location(self, location_name):
        """Get latitude and longitude from location name."""
        encoded_location = urllib.parse.quote(location_name)
        url = f"{self.geocode_base_url}/{encoded_location}.json"
        params = {'key': self.api_key, 'limit': 1}
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('results') and len(data['results']) > 0:
                position = data['results'][0]['position']
                return position['lat'], position['lon']
            else:
                logger.warning(f"No coordinates found for {location_name}")
                return None, None
        except Exception as e:
            logger.error(f"Error geocoding {location_name}: {str(e)}")
            return None, None
    
    def get_nearby_places(self, lat, lon, radius=1000, limit=100):
        """Fetch nearby places from TomTom Places API."""
        params = {
            'lat': lat,
            'lon': lon,
            'key': self.api_key,
            'radius': radius,
            'limit': limit
        }
        
        try:
            response = requests.get(self.places_api_url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API Error: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Unexpected Error: {str(e)}")
            return None
    
    def extract_poi_categories(self, api_response):
        """Extract and count POI categories from API response."""
        category_counts = {cat: 0 for cat in self.poi_features}
        
        if not api_response or 'results' not in api_response:
            return category_counts
        
        for result in api_response['results']:
            if 'poi' in result and 'classifications' in result['poi']:
                for classification in result['poi']['classifications']:
                    code = classification.get('code', '').upper().strip()
                    
                    if code and code in category_counts:
                        category_counts[code] += 1
        
        return category_counts
    
    def find_similar_locations(self, poi_counts, k=5):
        """Find k most similar locations based on POI features."""
        # Create feature vector
        feature_vector = np.array([[poi_counts.get(feat, 0) for feat in self.poi_features]])
        
        # Scale and find neighbors
        X_scaled = self.scaler_similarity.transform(feature_vector)
        distances, indices = self.knn_similarity.kneighbors(X_scaled, n_neighbors=k)
        
        # Create results DataFrame
        similar_locations = self.traffic_df.iloc[indices[0]].copy()
        similar_locations['similarity_distance'] = distances[0]
        
        return similar_locations
    
    def predict_severity(self, poi_counts):
        """Predict traffic severity using KNN classifier."""
        # Create feature vector
        feature_vector = np.array([[poi_counts.get(f, 0) for f in self.poi_features]])
        
        # Scale and predict
        X_scaled = self.scaler_classifier.transform(feature_vector)
        
        prediction = self.knn_classifier.predict(X_scaled)[0]
        probabilities = self.knn_classifier.predict_proba(X_scaled)[0]
        classes = self.knn_classifier.classes_
        prob_dict = dict(zip(classes, probabilities))
        
        return prediction, prob_dict
    
    def predict(self, location_name, radius=1000, k_similar=5):
        """
        Complete prediction pipeline for a location.
        
        Args:
            location_name: Name of the location/city
            radius: Search radius in meters for POI search
            k_similar: Number of similar locations to find
        
        Returns:
            dict: Prediction results with insights
        """
        logger.info("="*80)
        logger.info(f"🔍 KNN TRAFFIC PREDICTION FOR: {location_name}")
        logger.info(f"   Model Type: {self.model_type}")
        logger.info("="*80)
        
        # Step 1: Get coordinates
        logger.info(f"\n📍 Step 1: Geocoding location...")
        lat, lon = self.get_coordinates_from_location(location_name)
        
        if lat is None or lon is None:
            return {
                'success': False,
                'error': f'Location not found: {location_name}'
            }
        
        logger.info(f"   ✓ Coordinates: ({lat:.6f}, {lon:.6f})")
        
        # Step 2: Get nearby POIs
        logger.info(f"\n🏢 Step 2: Fetching nearby POIs (radius: {radius}m)...")
        api_response = self.get_nearby_places(lat, lon, radius=radius)
        
        if not api_response:
            return {
                'success': False,
                'error': 'Failed to fetch POI data'
            }
        
        total_pois = api_response.get('summary', {}).get('totalResults', 0)
        fetched_pois = api_response.get('summary', {}).get('numResults', 0)
        logger.info(f"   ✓ Found {total_pois} POIs (fetched {fetched_pois})")
        
        # Step 3: Extract POI categories
        logger.info(f"\n📊 Step 3: Extracting POI categories...")
        poi_counts = self.extract_poi_categories(api_response)
        
        non_zero_pois = {k: v for k, v in poi_counts.items() if v > 0}
        logger.info(f"   ✓ Found {len(non_zero_pois)} different POI categories")
        
        # Step 4: Find similar locations
        logger.info(f"\n🔍 Step 4: Finding {k_similar} most similar locations...")
        similar_locations = self.find_similar_locations(poi_counts, k=k_similar)
        
        logger.info(f"   ✓ Similar locations found!")
        logger.info(f"\n   Top 3 Similar Locations:")
        for i, row in similar_locations.head(3).iterrows():
            logger.info(f"      {i+1}. {row['location_name']}")
        
        # Step 5: Predict severity
        logger.info(f"\n🔮 Step 5: Predicting traffic severity...")
        severity, probabilities = self.predict_severity(poi_counts)
        
        # Map numeric severity to category
        if self.model_type == 'new_severity_logical':
            severity_categories = ['LOW', 'MODERATE', 'HIGH', 'VERY_HIGH']
            severity_idx = int(severity)
            severity_category = severity_categories[min(severity_idx, len(severity_categories)-1)]
        else:
            severity_category = severity
        
        logger.info(f"   ✓ Predicted Severity: {severity_category}")
        
        # Step 6: Get hourly traffic flow from most similar city
        most_similar_city = similar_locations.iloc[0]['location_name']
        city_traffic = self.traffic_df[
            self.traffic_df['location_name'] == most_similar_city
        ].copy()
        
        # Filter for hours 6-21
        city_traffic = city_traffic[
            (city_traffic['hour_label'] >= 6) & 
            (city_traffic['hour_label'] <= 21)
        ].sort_values('hour_label')
        
        # Build hourly forecast
        hourly_forecast = []
        for _, row in city_traffic.iterrows():
            hourly_forecast.append({
                'hour': int(row['hour_label']),
                'severity': row[self.model_type],
                'current_speed': float(row['current_speed']),
                'free_flow_speed': float(row['free_flow_speed']),
                'congestion_ratio': float(row['congestion_ratio']),
                'confidence': float(row.get('confidence', 0.8))
            })
        
        # Step 7: Generate insights
        insights = self.insight_engine.generate_insights(
            location_name=location_name,
            poi_counts=poi_counts,
            city_traffic_df=city_traffic
        )
        
        # Build result
        result = {
            'success': True,
            'location': location_name,
            'coordinates': {'latitude': lat, 'longitude': lon},
            'prediction': {
                'severity': severity_category,
                'severity_score': float(severity),
                'model_type': self.model_type,
                'probabilities': {str(k): float(v) for k, v in probabilities.items()}
            },
            'poi_summary': {
                'total_pois': total_pois,
                'top_categories': sorted(
                    [(k, v) for k, v in non_zero_pois.items()],
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
            },
            'similar_locations': similar_locations['location_name'].tolist(),
            'most_similar_city': most_similar_city,
            'hourly_forecast': hourly_forecast,
            'insights': insights
        }
        
        return result
    
    def predict_location(self, location_name):
        """
        Simplified prediction method for API compatibility.
        
        Args:
            location_name: Name of the location
        
        Returns:
            dict: Prediction results
        """
        return self.predict(location_name)


def predict_traffic_flow(input_data):
    """
    Predict traffic flow for given input data.
    
    Args:
        input_data: Dict with 'location' key
        
    Returns:
        dict: Prediction results
    """
    predictor = KNNTrafficPredictor(model_type='new_severity_logical')
    location = input_data.get('location', '')
    
    if not location:
        return {'success': False, 'error': 'Location name is required'}
    
    return predictor.predict(location)


def main():
    """Main function for testing."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict_knn.py <location_name>")
        print("Example: python predict_knn.py 'Andheri, Mumbai'")
        return
    
    location = ' '.join(sys.argv[1:])
    
    # Choose model type
    print("\nChoose severity model:")
    print("  1. new_severity (Quartile-based)")
    print("  2. new_severity_logical (Threshold-based) [DEFAULT]")
    choice = input("Enter choice (1 or 2, default=2): ").strip()
    
    model_type = 'new_severity_logical' if choice != '1' else 'new_severity'
    
    predictor = KNNTrafficPredictor(model_type=model_type)
    result = predictor.predict(location)
    
    if result['success']:
        print("\n" + "="*80)
        print(f"📍 PREDICTION RESULTS FOR: {result['location']}")
        print("="*80)
        
        pred = result['prediction']
        print(f"\n🚦 Traffic Severity: {pred['severity']}")
        print(f"   Score: {pred['severity_score']}")
        print(f"   Model: {pred['model_type']}")
        
        print(f"\n🎯 Confidence Scores:")
        for sev, prob in pred['probabilities'].items():
            bar = '█' * int(float(prob) * 50)
            print(f"   {sev:10s}: {prob:.2%} {bar}")
        
        print(f"\n🏢 POI Summary:")
        print(f"   Total POIs: {result['poi_summary']['total_pois']}")
        print(f"   Top Categories:")
        for category, count in result['poi_summary']['top_categories'][:5]:
            print(f"      • {category}: {count}")
        
        print(f"\n📍 Most Similar City: {result['most_similar_city']}")
        
        print(f"\n🕐 Hourly Traffic Forecast (6 AM - 9 PM):")
        print(f"{'Hour':<10} {'Severity':<15} {'Speed':<12} {'Congestion':<15}")
        print("-"*60)
        for forecast in result['hourly_forecast']:
            hour = f"{forecast['hour']:02d}:00"
            severity = str(forecast['severity'])
            speed = f"{forecast['current_speed']:.0f} km/h"
            congestion = f"{forecast['congestion_ratio']:.2f}"
            print(f"{hour:<10} {severity:<15} {speed:<12} {congestion:<15}")
        
        insights = result['insights']
        print(f"\n✨ Area Insights:")
        print(f"   Zone: {insights['zone_classification']['primary']}")
        print(f"   {insights['zone_classification']['vibe']}")
        print(f"\n   {insights['summary']}")
        
    else:
        print(f"\n❌ Error: {result['error']}")


if __name__ == "__main__":
    main()