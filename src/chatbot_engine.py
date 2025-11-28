"""
Conversational chatbot engine combining KNN predictions with external APIs and LLM.
"""

import os
import requests
import json
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from groq import Groq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load API keys
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")
OWM_API_KEY = os.getenv("OWM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    logger.warning("⚠️ GROQ_API_KEY not set - conversational responses will be disabled")
    groq_client = None
else:
    groq_client = Groq(api_key=GROQ_API_KEY)


class ChatbotEngine:
    """Enhances KNN predictions with real-time APIs and LLM reasoning."""
    
    def __init__(self, api_key=None):
        """Initialize chatbot with Groq API and KNN predictor."""
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.client = Groq(api_key=self.api_key)
        self.model = "llama-3.3-70b-versatile"
        
        # ✅ CHANGED: Import KNN predictor instead of RF
        try:
            from src.predict_knn import KNNTrafficPredictor
            self.predictor = KNNTrafficPredictor(model_type='new_severity_logical')
            logger.info("✅ KNN predictor loaded for chatbot")
        except Exception as e:
            logger.warning(f"⚠️ Could not load KNN predictor: {e}")
            self.predictor = None

        self.tomtom_key = TOMTOM_API_KEY
        self.owm_key = OWM_API_KEY
        self.has_external_apis = bool(TOMTOM_API_KEY and OWM_API_KEY)
        
        if not self.has_external_apis:
            logger.warning("⚠️ External API keys not configured - using KNN model only")
    
    def get_real_time_traffic(self, lat: float, lon: float) -> Dict:
        """Fetch current traffic from TomTom Flow API."""
        if not self.tomtom_key:
            return {"current_speed": None, "free_flow_speed": None, "confidence": 0}
        
        try:
            url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
            params = {"point": f"{lat},{lon}", "key": self.tomtom_key}
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            data = response.json()
            
            seg = data.get("flowSegmentData", {})
            return {
                "current_speed": seg.get("currentSpeed", 0),
                "free_flow_speed": seg.get("freeFlowSpeed", 1),
                "confidence": seg.get("confidence", 0.5)
            }
        except Exception as e:
            logger.warning(f"Traffic API error: {e}")
            return {"current_speed": None, "free_flow_speed": None, "confidence": 0}
    
    def get_weather(self, lat: float, lon: float) -> Dict:
        """Fetch current weather from OpenWeatherMap."""
        if not self.owm_key:
            return {}
        
        try:
            url = "https://api.openweathermap.org/data/2.5/weather"
            params = {"lat": lat, "lon": lon, "appid": self.owm_key, "units": "metric"}
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            data = response.json()
            
            return {
                "condition": data.get("weather", [{}])[0].get("main", "Unknown"),
                "description": data.get("weather", [{}])[0].get("description", ""),
                "temp": data.get("main", {}).get("temp"),
                "humidity": data.get("main", {}).get("humidity"),
                "wind_speed": data.get("wind", {}).get("speed")
            }
        except Exception as e:
            logger.warning(f"Weather API error: {e}")
            return {}
    
    def get_incidents(self, lat: float, lon: float, delta: float = 0.02) -> list:
        """Fetch traffic incidents from TomTom."""
        if not self.tomtom_key:
            return []
        
        try:
            url = "https://api.tomtom.com/traffic/services/5/incidentsDetails"
            bbox = f"{lon-delta},{lat-delta},{lon+delta},{lat+delta}"
            params = {"bbox": bbox, "key": self.tomtom_key}
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            return response.json().get("incidents", [])
        except Exception as e:
            logger.warning(f"Incidents API error: {e}")
            return []
    
    def merge_insights(self, knn_result: Dict, lat: float, lon: float, mode: str) -> Dict:
        """
        Combine KNN model predictions with real-time external data.
        
        Args:
            knn_result: Result from KNN predictor
            lat: Latitude
            lon: Longitude
            mode: Travel mode (drive/walk/deliver)
        """
        logger.info("🔄 Enriching KNN predictions with real-time data...")
        
        # Fetch external data
        real_traffic = self.get_real_time_traffic(lat, lon)
        incidents = self.get_incidents(lat, lon)
        weather = self.get_weather(lat, lon)
        
        # Extract KNN predictions
        knn_zone = knn_result['insights']['zone_classification']
        knn_scores = knn_result['insights']['scores']
        knn_hourly = knn_result['hourly_forecast']
        knn_lifestyle = knn_result['insights']['lifestyle_insights']
        
        # Get current hour prediction
        current_hour = datetime.now().hour
        current_prediction = next((h for h in knn_hourly if h['hour'] == current_hour), knn_hourly[0])
        
        # Calculate traffic statistics from hourly forecast
        severities = [h['severity'] for h in knn_hourly]
        severity_map = {'LOW': 0, 'MODERATE': 1, 'HIGH': 2, 'VERY_HIGH': 3}
        avg_severity = sum(severity_map.get(s, 0) for s in severities) / len(severities) if severities else 1
        
        morning_hours = [h for h in knn_hourly if 6 <= h['hour'] <= 9]
        evening_hours = [h for h in knn_hourly if 17 <= h['hour'] <= 20]
        
        morning_congestion = sum(h['congestion_ratio'] for h in morning_hours) / len(morning_hours) if morning_hours else 0
        evening_congestion = sum(h['congestion_ratio'] for h in evening_hours) / len(evening_hours) if evening_hours else 0
        avg_congestion = sum(h['congestion_ratio'] for h in knn_hourly) / len(knn_hourly) if knn_hourly else 0
        
        # Use real-time data if available, otherwise fallback to KNN
        predicted_speed = real_traffic['current_speed'] if real_traffic['current_speed'] else current_prediction['current_speed']
        predicted_free_flow = real_traffic['free_flow_speed'] if real_traffic['free_flow_speed'] else current_prediction['free_flow_speed']
        
        # Merge into unified context
        merged = {
            # KNN Model predictions
            "predicted_zone": knn_zone['primary'],
            "zone_vibe": knn_zone['vibe'],
            "zone_category": knn_zone['sub_category'],
            "avg_congestion": avg_congestion,
            "morning_congestion": morning_congestion,
            "evening_congestion": evening_congestion,
            "walkability": knn_scores.get('walkability_score', 5),
            "nightlife": knn_scores.get('convenience_score', 5),  # Using convenience as proxy for nightlife
            "parking_ease": 10 - knn_scores.get('business_score', 5),  # Inverse of business activity
            "family_friendliness": knn_scores.get('liveability_score', 5),
            
            # Current hour prediction (from KNN model)
            "current_hour": current_hour,
            "current_severity": current_prediction['severity'],
            "predicted_congestion": current_prediction['congestion_ratio'],
            
            # Real-time data (if available)
            "current_speed": predicted_speed,
            "free_flow_speed": predicted_free_flow,
            "speed_ratio": predicted_speed / max(1, predicted_free_flow),
            "active_incidents": len(incidents),
            "incident_details": [
                {"type": inc.get("properties", {}).get("iconCategory"), 
                 "delay": inc.get("properties", {}).get("delay", 0)}
                for inc in incidents[:3]
            ],
            "weather": weather,
            
            # Context
            "mode": mode,
            "location": knn_result['location'],
            "data_sources": self._get_active_sources(real_traffic, weather, incidents),
            
            # Similar locations from KNN
            "similar_locations": knn_result.get('similar_locations', [])
        }
        
        logger.info(f"✅ Merged insights: Zone={merged['predicted_zone']}, Severity={merged['current_severity']}")
        return merged
    
    def _get_active_sources(self, real_traffic, weather, incidents) -> list:
        """Track which data sources are active."""
        sources = ["KNN Model"]
        
        if real_traffic.get('current_speed'):
            sources.append("TomTom Traffic")
        if weather:
            sources.append("OpenWeatherMap")
        if incidents:
            sources.append("Traffic Incidents")
        
        return sources
    
    def generate_conversational_response(self, prediction_result, user_question):
        """
        Generate conversational response using Groq LLM based on KNN prediction.
        
        Args:
            prediction_result: Dict from KNN prediction
            user_question: User's question string
            
        Returns:
            dict: Response with answer and metadata
        """
        try:
            # Extract relevant data from KNN prediction
            location = prediction_result.get('location', 'Unknown')
            prediction = prediction_result.get('prediction', {})
            severity = prediction.get('severity', 'UNKNOWN')
            severity_score = prediction.get('severity_score', 0)
            
            insights = prediction_result.get('insights', {})
            zone = insights.get('zone_classification', {})
            lifestyle = insights.get('lifestyle_insights', {})
            scores = insights.get('scores', {})
            
            poi_summary = prediction_result.get('poi_summary', {})
            
            # ✅ Build context from KNN prediction
            context = f"""
Location: {location}

Traffic Prediction (KNN Model):
- Severity: {severity} ({severity_score:.2f}/4.0)
- Model: K-Nearest Neighbors based on POI similarity

Area Information:
- Zone Type: {zone.get('primary', 'Unknown')}
- Category: {zone.get('sub_category', 'Unknown')}
- Vibe: {zone.get('vibe', '')}

POI Summary:
- Total POIs: {poi_summary.get('total_pois', 0)}

Lifestyle Insights:
- Best For: {', '.join(lifestyle.get('best_for', []))}
- Ideal Times: {', '.join(lifestyle.get('ideal_times', []))}
- Recommendations: {', '.join(lifestyle.get('recommendations', []))}

Scores (0-10):
- Walkability: {scores.get('walkability_score', 0):.1f}/10
- Liveability: {scores.get('liveability_score', 0):.1f}/10
- Business Friendliness: {scores.get('business_score', 0):.1f}/10
- Safety: {scores.get('safety_score', 0):.1f}/10
- Convenience: {scores.get('convenience_score', 0):.1f}/10

Summary: {insights.get('summary', '')}
"""

            prompt = f"""
You are a helpful assistant with expertise in traffic patterns, area insights, and travel recommendations.

Based on the following information, answer the user's question clearly and informatively.

{context}

USER QUESTION: {user_question}

Provide your answer:
"""

            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500
            )
            
            answer = completion.choices[0].message.content.strip()
            
            return {
                "answer": answer,
                "confidence": 0.85,
                "sources": prediction_result.get('data_sources', [])
            }
            
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return self._generate_fallback_response(prediction_result, user_question)
    
    def _build_conversational_prompt(self, insights: Dict, question: str) -> str:
        """Build enhanced conversational prompt."""
        
        weather_info = ""
        if insights.get('weather'):
            w = insights['weather']
            weather_info = f"Weather: {w.get('condition', 'Unknown')}, {w.get('temp', 'N/A')}°C"
        
        incidents_info = ""
        if insights['active_incidents'] > 0:
            incidents_info = f"⚠️ {insights['active_incidents']} active traffic incidents nearby"
        
        return f"""You are a traffic prediction assistant using KNN (K-Nearest Neighbors) model.

LOCATION INFO:
- Area: {insights['predicted_zone']}
- Vibe: {insights['zone_vibe']}
- Category: {insights['zone_category']}

CURRENT TRAFFIC (Hour {insights['current_hour']}):
- Severity: {insights['current_severity']}
- Congestion: {insights['predicted_congestion']:.0%}
- Speed: {insights['current_speed']:.0f} km/h (free flow: {insights['free_flow_speed']:.0f} km/h)
- Speed Ratio: {insights['speed_ratio']:.0%}

LIFESTYLE SCORES (0-10):
- Walkability: {insights['walkability']}/10
- Parking Ease: {insights['parking_ease']}/10
- Nightlife: {insights['nightlife']}/10
- Family-Friendly: {insights['family_friendliness']}/10

TRAFFIC PATTERNS:
- Morning Congestion: {insights['morning_congestion']:.0%}
- Evening Congestion: {insights['evening_congestion']:.0%}
- Daily Average: {insights['avg_congestion']:.0%}

{weather_info}
{incidents_info}

TRAVEL MODE: {insights['mode']}

DATA SOURCES: {', '.join(insights['data_sources'])}

USER QUESTION: {question}

Provide a helpful, conversational answer based on the data above. Be specific, practical, and friendly. 
If the question is about safety, parking, best times to visit, or traffic conditions - give actionable advice."""
    
    def _generate_fallback_response(self, insights: Dict, question: str) -> Dict:
        """Generate rule-based response when LLM unavailable."""
        
        question_lower = question.lower()
        zone = insights['predicted_zone']
        severity = insights['current_severity']
        congestion = insights['predicted_congestion']
        
        # Pattern matching for common questions
        if any(word in question_lower for word in ['crowded', 'busy', 'traffic', 'congestion']):
            if severity in ['HIGH', 'SEVERE']:
                answer = f"🚦 Yes, it's quite crowded right now. The {zone} is experiencing {severity} traffic with {congestion:.0%} congestion. Consider alternate routes or waiting 1-2 hours."
            elif severity == 'MODERATE':
                answer = f"🟡 Traffic is moderate in this {zone}. Congestion is at {congestion:.0%}. Expect some delays but nothing major."
            else:
                answer = f"✅ Traffic is light! The {zone} has {severity} severity with only {congestion:.0%} congestion. Good time to travel."
        
        elif any(word in question_lower for word in ['safe', 'safety']):
            answer = f"🛡️ This {zone} is generally safe. Current traffic severity is {severity}. Stay alert during rush hours and follow traffic rules."
        
        elif any(word in question_lower for word in ['park', 'parking']):
            parking = insights['parking_ease']
            if parking < 4:
                answer = f"🚫 Parking is very difficult here (score: {parking}/10). The {zone} has limited spots. Use public transport or ride-sharing."
            elif parking < 7:
                answer = f"⚠️ Parking is challenging (score: {parking}/10). Arrive early or consider paid parking."
            else:
                answer = f"✅ Parking is relatively easy (score: {parking}/10). You should find spots without much hassle."
        
        else:
            answer = f"This {zone} has {severity} traffic with {congestion:.0%} congestion. {insights['zone_vibe']}"
        
        return {
            "answer": answer,
            "confidence": 0.6,
            "sources": ["KNN Model", "Rule-based fallback"]
        }


# ===== EXAMPLE USAGE =====

if __name__ == "__main__":
    # Test without full integration
    chatbot = ChatbotEngine()
    
    # Mock KNN result
    mock_knn = {
        "location": "Koregaon Park, Pune",
        "hourly_forecast": [{"hour": 18, "severity": "MODERATE", "congestion_ratio": 0.75, "current_speed": 28, "free_flow_speed": 35}],
        "insights": {
            "zone_classification": {"primary": "Entertainment Zone", "vibe": "🎭 Lively", "sub_category": "Dining & Events"},
            "traffic_stats": {"avg_congestion": 0.75, "morning_congestion": 0.65, "evening_congestion": 0.85},
            "scores": {"walkability_score": 8, "nightlife_score": 9, "parking_ease_score": 3, "family_friendliness": 6}
        }
    }
    
    merged = chatbot.merge_insights(mock_knn, lat=18.5362, lon=73.8967, mode="walk")
    print(json.dumps(merged, indent=2))
    
    # Test different questions
    questions = [
        "Is it crowded right now?",
        "Can I find parking easily?",
        "Is it good for a walk?",
        "Where can I eat?"
    ]
    
    for q in questions:
        response = chatbot.generate_conversational_response(merged, q)
        print(f"\nQ: {q}")
        print(f"A: {response['answer']}")