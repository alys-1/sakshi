"""
FastAPI application for traffic prediction API (CSV-only version) with Safe Route functionality.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import logging
from pathlib import Path
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
import math
import requests

# ✅ Load environment variables FIRST
from dotenv import load_dotenv
load_dotenv()  # Must be before other imports that use os.getenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from predict import TrafficPredictor
from src.chatbot_engine import ChatbotEngine

# Import safe route models and calculator
from safety_models import (
    RouteRequest, RouteResponse, Route, RoutePoint, HealthCheck,
    Coordinates
)
from safety_calculator import SafetyCalculator, RouteOptimizer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize predictor (lazy loading)
predictor = None
pois_df = None

# Initialize chatbot (lazy load)
chatbot_engine = None

# Initialize safety calculator (lazy loading)
safety_calculator = None


def load_data():
    """Load POI data and initialize predictor (CSV only)."""
    global predictor, pois_df
    
    if predictor is None:
        logger.info("🔄 Initializing predictor...")
        predictor = TrafficPredictor()
        predictor.load_models()
        logger.info("✅ Predictor loaded with all 5 models")
    
    if pois_df is None:
        pois_path = Path('C:/PROJECT/ML Projects/Katalyst_TOMTOM/Katathon-Hackathon/data/pois.csv')
        
        if not pois_path.exists():
            raise FileNotFoundError(f"POI data file not found: {pois_path}")
        
        logger.info(f"Loading POI data from {pois_path}")
        pois_df = pd.read_csv(pois_path)
        logger.info(f"✅ Loaded {len(pois_df)} locations")


def load_chatbot():
    """Initialize chatbot engine."""
    global chatbot_engine
    if chatbot_engine is None:
        logger.info("🤖 Initializing chatbot engine...")
        chatbot_engine = ChatbotEngine()
        logger.info("✅ Chatbot ready")


def load_safety_calculator():
    """Initialize safety calculator for safe routes."""
    global safety_calculator
    if safety_calculator is None:
        logger.info("🛡️ Initializing safety calculator...")
        safety_calculator = SafetyCalculator("safety_data.json")
        logger.info(f"✅ Safety calculator loaded with {len(safety_calculator.danger_zones)} danger zones")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    try:
        load_data()
        logger.info("API ready to serve predictions")
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")


app = FastAPI(
    title="Traffic Severity Prediction API",
    description="Predict hourly traffic severity and generate urban insights for any location",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    location: str


class PredictionResponse(BaseModel):
    hourly_forecast: list
    insights: dict


class ChatRequest(BaseModel):
    location: str
    question: str
    mode: str = "drive"  # drive | walk | deliver
    time: Optional[str] = None  # "now" or "HH:MM" or ISO


class ChatResponse(BaseModel):
    answer: str
    confidence: float
    sources: list
    merged_insights: dict
    rf_prediction: dict


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Traffic Severity Prediction & Safe Route API",
        "version": "1.0.0",
        "endpoints": {
            "traffic_prediction": {
                "/predict": "POST - Predict traffic for a location",
                "/chat": "POST - Conversational predictions with LLM",
                "/locations": "GET - List available locations"
            },
            "safe_routes": {
                "/api/routes": "POST - Calculate 3 safest routes between source and destination",
                "/api/routes/safe": "POST - Alternative safe route endpoint",
                "/api/danger-zones": "GET - Get all registered danger zones",
                "/api/statistics": "GET - Get danger zones statistics",
                "/health": "GET - Health check"
            },
            "docs": "/docs"
        }
    }


@app.get("/locations")
async def list_locations():
    """List all available locations."""
    try:
        load_data()
        locations = pois_df['location_name'].unique().tolist()
        return {
            "locations": locations,
            "count": len(locations)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading locations: {str(e)}")


@app.post("/predict", response_model=PredictionResponse)
async def predict_traffic(request: PredictionRequest):
    """
    Predict hourly traffic severity and generate insights for a location.
    
    Args:
        request: PredictionRequest with location name
        
    Returns:
        PredictionResponse with hourly forecast and insights
    """
    try:
        load_data()
        
        location_name = request.location
        
        # Validate location exists
        if location_name not in pois_df['location_name'].values:
            available_locations = pois_df['location_name'].unique().tolist()[:10]
            raise HTTPException(
                status_code=404,
                detail=f"Location '{location_name}' not found. Available locations (sample): {available_locations}"
            )
        
        # Make prediction
        result = predictor.predict_location(location_name, pois_df)
        
        logger.info(f"Prediction completed for location: {location_name}")
        
        return PredictionResponse(
            hourly_forecast=result['hourly_forecast'],
            insights=result['insights']
        )
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat_with_predictions(request: ChatRequest):
    """
    🤖 Conversational endpoint: Combines RF predictions + real-time APIs + LLM.
    
    Example request:
    {
      "location": "Koregaon Park, Pune, Maharashtra",
      "question": "Is it safe to drive right now?",
      "mode": "drive",
      "time": "now"
    }
    """
    try:
        load_data()
        load_chatbot()
        
        location_name = request.location
        
        # Validate location
        if location_name not in pois_df['location_name'].values:
            raise HTTPException(404, f"Location '{location_name}' not found")
        
        # Step 1: Get RF model predictions
        logger.info(f"🎯 Getting RF predictions for: {location_name}")
        rf_result = predictor.predict_location(location_name, pois_df)
        
        # Step 2: Get coordinates for external APIs
        location_row = pois_df[pois_df['location_name'] == location_name].iloc[0]
        lat = float(location_row.get('latitude', 18.5))
        lon = float(location_row.get('longitude', 73.8))
        
        # Step 3: Merge RF predictions with real-time data
        merged_insights = chatbot_engine.merge_insights(rf_result, lat, lon, request.mode)
        
        # Step 4: Generate LLM response
        logger.info(f"🤖 Generating conversational response for: '{request.question}'")
        llm_response = chatbot_engine.generate_conversational_response(merged_insights, request.question)
        
        return ChatResponse(
            answer=llm_response['answer'],
            confidence=llm_response['confidence'],
            sources=llm_response['sources'],
            merged_insights=merged_insights,
            rf_prediction=rf_result
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(500, f"Internal error: {str(e)}")


# ============================================================================
# SAFE ROUTE APIs
# ============================================================================

def generate_fallback_routes(source: Coordinates, destination: Coordinates) -> tuple:
    """
    Generate fallback mock routes when TomTom API is unavailable
    
    Returns tuple: (list of routes, distance_km, duration_minutes)
    """
    source_lat, source_lon = source.latitude, source.longitude
    dest_lat, dest_lon = destination.latitude, destination.longitude
    
    # Generate 3 different routes with slight variations
    # Route 1: Direct path with slight north deviation
    route1 = []
    for i in range(11):
        lat = source_lat + (dest_lat - source_lat) * (i / 10)
        lon = source_lon + (dest_lon - source_lon) * (i / 10)
        if i % 2 == 0:
            lat += 0.003  # Slight north deviation
        route1.append((lat, lon))
    
    # Route 2: Direct path with slight south deviation
    route2 = []
    for i in range(11):
        lat = source_lat + (dest_lat - source_lat) * (i / 10)
        lon = source_lon + (dest_lon - source_lon) * (i / 10)
        if i % 2 == 0:
            lat -= 0.003  # Slight south deviation
        route2.append((lat, lon))
    
    # Route 3: Longer path with more waypoints
    route3 = []
    for i in range(15):
        lat = source_lat + (dest_lat - source_lat) * (i / 14)
        lon = source_lon + (dest_lon - source_lon) * (i / 14)
        if i % 3 == 0:
            lon += 0.002  # East deviation
        else:
            lon -= 0.001  # West deviation
        route3.append((lat, lon))
    
    # Calculate distance and duration for fallback
    R = 6371  # Earth's radius in km
    phi1 = math.radians(source_lat)
    phi2 = math.radians(dest_lat)
    delta_phi = math.radians(dest_lat - source_lat)
    delta_lambda = math.radians(dest_lon - source_lon)
    
    a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    distance_km = R * c
    duration_minutes = (distance_km / 40) * 60
    
    return [route1, route2, route3], distance_km, duration_minutes


@app.get("/health", response_model=HealthCheck)
async def health_check_safe():
    """Health check endpoint for safe routes."""
    return HealthCheck(
        status="healthy",
        message="SafeRoute API is running"
    )


@app.post("/api/routes", response_model=RouteResponse)
async def calculate_safe_routes(request: RouteRequest):
    """
    Main endpoint to calculate 3 safest routes between source and destination.
    
    Args:
        request: RouteRequest with source, destination, and travel_mode
    
    Returns:
        RouteResponse with 3 routes ranked by safety
    """
    try:
        load_safety_calculator()
        
        # Validate coordinates
        if not (-90 <= request.source.latitude <= 90 and -180 <= request.source.longitude <= 180):
            raise HTTPException(status_code=400, detail="Invalid source coordinates")
        if not (-90 <= request.destination.latitude <= 90 and -180 <= request.destination.longitude <= 180):
            raise HTTPException(status_code=400, detail="Invalid destination coordinates")
        
        # Generate mock routes (fallback)
        mock_routes, distance_km, duration_minutes = generate_fallback_routes(
            request.source, 
            request.destination
        )
        
        # Process each route
        processed_routes = []
        for idx, route_points in enumerate(mock_routes):
            # Calculate danger index for this route
            danger_index, danger_points_count = safety_calculator.calculate_route_danger_index(route_points)
            
            # Get danger level and color
            danger_level, color_code = safety_calculator.get_danger_level_and_color(danger_index)
            
            # Convert points to RoutePoint objects
            route_points_objs = [RoutePoint(latitude=lat, longitude=lon) for lat, lon in route_points]
            
            # Create route object
            route = Route(
                route_id=idx,
                route_name=f"Route {idx + 1}",
                points=route_points_objs,
                distance=distance_km,
                duration=duration_minutes,
                danger_index=round(danger_index, 2),
                danger_level=danger_level,
                danger_points_count=danger_points_count,
                color_code=color_code
            )
            processed_routes.append(route.dict())
        
        # Sort routes by safety
        sorted_routes = RouteOptimizer.sort_routes_by_safety(processed_routes)
        
        # Convert back to Route objects
        final_routes = [Route(**route) for route in sorted_routes]
        
        logger.info(f"✅ Calculated {len(final_routes)} safe routes")
        
        # Return response
        return RouteResponse(
            source=request.source,
            destination=request.destination,
            routes=final_routes,
            travel_mode=request.travel_mode,
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Route calculation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/routes/safe", response_model=RouteResponse)
async def calculate_safe_routes_alt(request: RouteRequest):
    """
    Alternative endpoint for calculating safe routes (backwards compatibility)
    """
    return await calculate_safe_routes(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

