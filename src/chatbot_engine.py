"""
Conversational chatbot engine combining RF predictions with external APIs and LLM.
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

# ✅ FIX: Load API keys properly with fallback
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")
OWM_API_KEY = os.getenv("OWM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Validate critical keys
if not GROQ_API_KEY:
    logger.warning("⚠️ GROQ_API_KEY not set - conversational responses will be disabled")
    groq_client = None
else:
    groq_client = Groq(api_key=GROQ_API_KEY)


class ChatbotEngine:
    """Enhances RF predictions with real-time APIs and LLM reasoning."""
    
    def __init__(self):
        self.tomtom_key = TOMTOM_API_KEY
        self.owm_key = OWM_API_KEY
        self.has_external_apis = bool(TOMTOM_API_KEY and OWM_API_KEY)
        
        if not self.has_external_apis:
            logger.warning("⚠️ External API keys not configured - using RF model only")
        
    # ===== EXTERNAL API CALLS =====
    
    def get_real_time_traffic(self, lat: float, lon: float) -> Dict:
        """Fetch current traffic from TomTom Flow API."""
        if not self.tomtom_key:
            logger.debug("TomTom API key not configured, skipping real-time traffic")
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
        except requests.exceptions.HTTPError as e:
            logger.warning(f"TomTom API HTTP error: {e.response.status_code}")
            return {"current_speed": None, "free_flow_speed": None, "confidence": 0}
        except Exception as e:
            logger.warning(f"TomTom API error: {e}")
            return {"current_speed": None, "free_flow_speed": None, "confidence": 0}
    
    def get_nearby_pois(self, lat: float, lon: float, category: str = "7315", radius: int = 1000) -> list:
        """Fetch nearby POIs from TomTom."""
        if not self.tomtom_key:
            return []
        
        try:
            url = "https://api.tomtom.com/search/2/nearbySearch/.json"
            params = {
                "lat": lat, "lon": lon, "radius": radius,
                "categorySet": category, "key": self.tomtom_key
            }
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            return response.json().get("results", [])
        except Exception as e:
            logger.warning(f"POI API error: {e}")
            return []
    
    def get_incidents(self, lat: float, lon: float, delta: float = 0.02) -> list:
        """Fetch traffic incidents from TomTom."""
        if not self.tomtom_key:
            return []
        
        try:
            url = "https://api.tomtom.com/traffic/services/5/incidentsDetails"  # ✅ Fixed endpoint
            bbox = f"{lon-delta},{lat-delta},{lon+delta},{lat+delta}"
            params = {"bbox": bbox, "key": self.tomtom_key}
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            return response.json().get("incidents", [])
        except Exception as e:
            logger.warning(f"Incidents API error: {e}")
            return []
    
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
                "temp": data["main"]["temp"],
                "condition": data["weather"][0]["description"],
                "humidity": data["main"]["humidity"]
            }
        except Exception as e:
            logger.warning(f"Weather API error: {e}")
            return {}
    
    # ===== MERGE RF PREDICTIONS WITH REAL-TIME DATA =====
    
    def merge_insights(self, rf_result: Dict, lat: float, lon: float, mode: str) -> Dict:
        """Combine RF model predictions with real-time external data."""
        
        logger.info("🔄 Enriching RF predictions with real-time data...")
        
        # Fetch external data (gracefully handle failures)
        real_traffic = self.get_real_time_traffic(lat, lon)
        restaurants = self.get_nearby_pois(lat, lon, category="7315", radius=1000)
        incidents = self.get_incidents(lat, lon)
        weather = self.get_weather(lat, lon)
        
        # Extract RF predictions
        rf_zone = rf_result['insights']['zone_classification']
        rf_traffic = rf_result['insights']['traffic_stats']
        rf_scores = rf_result['insights']['scores']
        rf_hourly = rf_result['hourly_forecast']
        
        # Get current hour prediction
        current_hour = datetime.now().hour
        current_prediction = next((h for h in rf_hourly if h['hour'] == current_hour), rf_hourly[0])
        
        # ✅ Use RF predictions as fallback when external APIs fail
        predicted_speed = real_traffic['current_speed'] if real_traffic['current_speed'] else current_prediction['current_speed']
        predicted_free_flow = real_traffic['free_flow_speed'] if real_traffic['free_flow_speed'] else current_prediction['free_flow_speed']
        
        # Merge into unified context
        merged = {
            # RF Model predictions
            "predicted_zone": rf_zone['primary'],
            "zone_vibe": rf_zone['vibe'],
            "zone_category": rf_zone['sub_category'],
            "avg_congestion": rf_traffic['avg_congestion'],
            "morning_congestion": rf_traffic['morning_congestion'],
            "evening_congestion": rf_traffic['evening_congestion'],
            "walkability": rf_scores['walkability_score'],
            "nightlife": rf_scores['nightlife_score'],
            "parking_ease": rf_scores['parking_ease_score'],
            "family_friendliness": rf_scores['family_friendliness'],
            
            # Current hour prediction (from RF model)
            "current_hour": current_hour,
            "current_severity": current_prediction['severity'],
            "predicted_congestion": current_prediction['congestion_ratio'],
            
            # Real-time data (if available)
            "current_speed": predicted_speed,
            "free_flow_speed": predicted_free_flow,
            "speed_ratio": predicted_speed / max(1, predicted_free_flow),
            "nearby_restaurants": len(restaurants),
            "active_incidents": len(incidents),
            "incident_details": [
                {"type": inc.get("properties", {}).get("iconCategory"), 
                 "delay": inc.get("properties", {}).get("delay", 0)}
                for inc in incidents[:3]  # Top 3
            ],
            "weather": weather,
            
            # Context
            "mode": mode,
            "location": rf_result['location'],
            "data_sources": self._get_active_sources(real_traffic, weather, incidents)
        }
        
        logger.info(f"✅ Merged insights: Zone={merged['predicted_zone']}, Severity={merged['current_severity']}")
        return merged
    
    def _get_active_sources(self, real_traffic, weather, incidents) -> list:
        """Track which data sources are active."""
        sources = ["RF Model (Trained on 150 locations)"]
        if real_traffic.get('current_speed'):
            sources.append("TomTom Real-Time Traffic")
        if weather:
            sources.append("OpenWeatherMap")
        if incidents:
            sources.append("TomTom Incidents")
        return sources
    
    # ===== LLM CONVERSATION (Enhanced) =====
    
    def generate_conversational_response(self, merged_insights: Dict, user_question: str) -> Dict:
        """Use GROQ LLM to generate human-friendly answer."""
        
        # ✅ Fallback if LLM unavailable
        if not groq_client:
            return self._generate_fallback_response(merged_insights, user_question)
        
        # Build enhanced prompt
        prompt = self._build_conversational_prompt(merged_insights, user_question)
        
        try:
            chat_completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role": "system", 
                        "content": (
                            "You are a friendly urban mobility assistant. "
                            "Provide natural, conversational answers in 2-4 sentences. "
                            "Use emojis occasionally. Be helpful and specific. "
                            "Focus on what matters to the user based on their question."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=300
            )
            
            answer = chat_completion.choices[0].message.content.strip()
            
            return {
                "answer": answer,
                "confidence": 0.85,
                "sources": merged_insights['data_sources']
            }
            
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return self._generate_fallback_response(merged_insights, user_question)
    
    def _build_conversational_prompt(self, insights: Dict, question: str) -> str:
        """Build enhanced conversational prompt."""
        
        # Extract key insights
        zone = insights['predicted_zone']
        vibe = insights['zone_vibe']
        severity = insights['current_severity']
        congestion = insights['predicted_congestion']
        hour = insights['current_hour']
        mode = insights['mode']
        
        # Build context based on question type
        question_lower = question.lower()
        
        context = f"""You are helping someone in {insights['location']}.

LOCATION CONTEXT:
- Zone: {zone} {vibe}
- Category: {insights['zone_category']}
- Current Time: {hour}:00

CURRENT CONDITIONS (Hour {hour}):
- Traffic Severity: {severity}
- Congestion: {congestion:.0%}
- Current Speed: {insights['current_speed']} km/h (typical: {insights['free_flow_speed']} km/h)

LIFESTYLE SCORES:
- Walkability: {insights['walkability']}/10
- Nightlife: {insights['nightlife']}/10
- Parking Ease: {insights['parking_ease']}/10
- Family Friendly: {insights['family_friendliness']}/10
"""

        # Add mode-specific context
        if mode == "drive":
            context += f"""
DRIVING CONTEXT:
- Morning Rush: {insights['morning_congestion']:.0%}
- Evening Rush: {insights['evening_congestion']:.0%}
- Active Incidents: {insights['active_incidents']}
"""
        elif mode == "walk":
            context += f"""
WALKING CONTEXT:
- Walkability Score: {insights['walkability']}/10
- Nearby Restaurants: {insights['nearby_restaurants']}
"""
        
        # Add weather if available
        if insights['weather']:
            context += f"\nWEATHER: {insights['weather'].get('condition')}, {insights['weather'].get('temp')}°C\n"
        
        context += f"\nUSER QUESTION: {question}\n\nProvide a natural, helpful answer (2-4 sentences) addressing their specific question."
        
        return context
    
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
                answer = f"🟡 It's moderately busy. The {zone} has {congestion:.0%} congestion right now. You might experience some delays, but it's manageable."
            else:
                answer = f"✅ No, it's not crowded! The {zone} is flowing smoothly with only {congestion:.0%} congestion. Good time to travel!"
        
        elif any(word in question_lower for word in ['walk', 'walking', 'pedestrian']):
            walkability = insights['walkability']
            if walkability >= 7:
                answer = f"🚶 Great for walking! This {zone} has a walkability score of {walkability}/10. The area is pedestrian-friendly with good sidewalks."
            else:
                answer = f"⚠️ Walking might be challenging here. Walkability score is {walkability}/10. This {zone} is more car-oriented."
        
        elif any(word in question_lower for word in ['park', 'parking']):
            parking = insights['parking_ease']
            if parking >= 7:
                answer = f"🅿️ Parking should be easy! Score: {parking}/10. The {zone} has good parking availability."
            elif parking >= 4:
                answer = f"🟡 Parking is moderate (score: {parking}/10). You might need to circle a bit. Consider arriving early."
            else:
                answer = f"🚫 Parking is very difficult here (score: {parking}/10). The {zone} has limited spots. Use public transport or ride-sharing."
        
        elif any(word in question_lower for word in ['food', 'restaurant', 'eat', 'dinner', 'lunch']):
            restaurants = insights['nearby_restaurants']
            answer = f"🍽️ There are {restaurants} restaurants within 1km of this {zone}. {'Good dining options!' if restaurants > 10 else 'Limited options nearby.'}"
        
        elif any(word in question_lower for word in ['safe', 'safety', 'secure']):
            answer = f"🛡️ This {zone} is generally safe. Current traffic severity is {severity}, which affects pedestrian safety. Stay alert during rush hours."
        
        elif any(word in question_lower for word in ['night', 'evening', 'late']):
            nightlife = insights['nightlife']
            if nightlife >= 7:
                answer = f"🌃 Great nightlife area! Score: {nightlife}/10. This {zone} stays active in evenings with plenty of options."
            else:
                answer = f"🌙 Not much nightlife here (score: {nightlife}/10). The {zone} is quieter in evenings."
        
        else:
            # Generic response
            answer = f"The {zone} is currently experiencing {severity} traffic ({congestion:.0%} congestion). It's a {insights['zone_vibe']} area. How can I help you plan your visit?"
        
        return {
            "answer": answer,
            "confidence": 0.6,
            "sources": ["RF Model (Rule-Based Response)"]
        }


# ===== EXAMPLE USAGE =====

if __name__ == "__main__":
    # Test without full integration
    chatbot = ChatbotEngine()
    
    # Mock RF result
    mock_rf = {
        "location": "Koregaon Park, Pune",
        "hourly_forecast": [{"hour": 18, "severity": "MODERATE", "congestion_ratio": 0.75, "current_speed": 28, "free_flow_speed": 35}],
        "insights": {
            "zone_classification": {"primary": "Entertainment Zone", "vibe": "🎭 Lively", "sub_category": "Dining & Events"},
            "traffic_stats": {"avg_congestion": 0.75, "morning_congestion": 0.65, "evening_congestion": 0.85},
            "scores": {"walkability_score": 8, "nightlife_score": 9, "parking_ease_score": 3, "family_friendliness": 6}
        }
    }
    
    merged = chatbot.merge_insights(mock_rf, lat=18.5362, lon=73.8967, mode="walk")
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