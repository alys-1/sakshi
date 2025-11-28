"""
FastAPI application for traffic prediction API (CSV-only version).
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

# ✅ Load environment variables FIRST
from dotenv import load_dotenv
load_dotenv()  # Must be before other imports that use os.getenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from predict import TrafficPredictor
from src.chatbot_engine import ChatbotEngine


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize predictor (lazy loading)
predictor = None
pois_df = None

# Initialize chatbot (lazy load)
chatbot_engine = None


def load_data():
    """Load POI data and initialize predictor (CSV only)."""
    global predictor, pois_df
    
    if predictor is None:
        logger.info("🔄 Initializing predictor...")
        predictor = TrafficPredictor()
        predictor.load_models()
        logger.info("✅ Predictor loaded with all 5 models")
    
    if pois_df is None:
        pois_path = Path('data/pois.csv')
        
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
        "message": "Traffic Severity Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Predict traffic for a location",
            "/chat": "POST - Conversational predictions with LLM",
            "/health": "GET - Health check",
            "/locations": "GET - List available locations",
            "/docs": "GET - Interactive API documentation"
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

