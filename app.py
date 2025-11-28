"""
FastAPI application for traffic prediction API (KNN version).
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import logging
from pathlib import Path
import os
import sys
from contextlib import asynccontextmanager

# ✅ Load environment variables FIRST
from dotenv import load_dotenv
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# ✅ CHANGED: Import KNN predictor instead of RF
from src.predict_knn import KNNTrafficPredictor
from src.chatbot_engine import ChatbotEngine
from src.reminder_scheduler import scheduler, Reminder, ReminderType, ReminderStatus
from src.whatsapp_service import whatsapp_service
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ✅ CHANGED: Initialize KNN predictor
predictor = None
pois_df = None  # Not used in KNN, but kept for API compatibility
chatbot_engine = None


def load_data():
    """Initialize KNN predictor."""
    global predictor
    
    if predictor is None:
        logger.info("🔄 Initializing KNN predictor...")
        predictor = KNNTrafficPredictor()
        predictor.load_models()
        logger.info("✅ KNN predictor loaded")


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
        await scheduler.start()
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")
    await scheduler.stop()


app = FastAPI(
    title="Traffic Severity Prediction API (KNN)",
    description="Predict hourly traffic severity using KNN model and generate urban insights",
    version="2.0.0",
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
    mode: str = "drive"
    time: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    confidence: float
    sources: list
    merged_insights: dict
    knn_prediction: dict  # ✅ CHANGED: renamed from rf_prediction


class ReminderRequest(BaseModel):
    message: str
    recipient: str
    reminder_type: str
    scheduled_time: str


class ReminderResponse(BaseModel):
    reminder_id: str
    message: str
    recipient: str
    reminder_type: str
    scheduled_time: str
    status: str
    created_at: str


class SOSRequest(BaseModel):
    """SOS message request."""
    origin: str
    destination: str
    phone_numbers: List[str]
    current_location: Optional[dict] = None


class SOSResponse(BaseModel):
    """SOS message response."""
    success: bool
    message: str
    sent_to: List[str]
    failed: List[dict] = []


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Traffic Severity Prediction API (KNN Model)",
        "version": "2.0.0",
        "model": "K-Nearest Neighbors",
        "endpoints": {
            "/predict": "POST - Predict traffic for a location",
            "/chat": "POST - Conversational predictions with LLM",
            "/sos": "POST - Send emergency SOS via WhatsApp",
            "/reminders": "POST - Schedule a reminder (WhatsApp/Email)",
            "/reminders": "GET - List all reminders",
            "/reminders/{reminder_id}": "GET - Get a specific reminder",
            "/reminders/{reminder_id}": "DELETE - Cancel/delete a reminder",
            "/reminders/stats": "GET - Get reminder statistics",
            "/health": "GET - Health check",
            "/docs": "GET - Interactive API documentation"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        load_data()
        return {
            "status": "healthy",
            "model": "KNN",
            "predictor_loaded": predictor is not None,
            "version": "2.0.0"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }


@app.post("/predict", response_model=PredictionResponse)
async def predict_traffic(request: PredictionRequest):
    """
    Predict hourly traffic severity using KNN model.
    
    Args:
        request: PredictionRequest with location name
        
    Returns:
        PredictionResponse with hourly forecast and insights
    """
    try:
        load_data()
        
        location_name = request.location
        
        # ✅ CHANGED: Use KNN predictor
        result = predictor.predict_location(location_name)
        
        logger.info(f"KNN prediction completed for: {location_name}")
        
        return PredictionResponse(
            hourly_forecast=result['hourly_forecast'],
            insights=result['insights']
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat_with_predictions(request: ChatRequest):
    """
    🤖 Conversational endpoint: Combines KNN predictions + real-time APIs + LLM.
    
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
        
        # Step 1: Get KNN model predictions
        logger.info(f"🎯 Getting KNN predictions for: {location_name}")
        knn_result = predictor.predict_location(location_name)
        
        # Step 2: Get coordinates
        lat = knn_result['coordinates']['latitude']
        lon = knn_result['coordinates']['longitude']
        
        # Step 3: Merge KNN predictions with real-time data
        merged_insights = chatbot_engine.merge_insights(knn_result, lat, lon, request.mode)
        
        # Step 4: Generate LLM response
        logger.info(f"🤖 Generating conversational response for: '{request.question}'")
        llm_response = chatbot_engine.generate_conversational_response(merged_insights, request.question)
        
        return ChatResponse(
            answer=llm_response['answer'],
            confidence=llm_response['confidence'],
            sources=llm_response['sources'],
            merged_insights=merged_insights,
            knn_prediction=knn_result
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(500, f"Internal error: {str(e)}")


@app.post("/sos", response_model=SOSResponse)
async def send_sos_alert(request: SOSRequest):
    """
    🆘 Send SOS alert to emergency contacts via WhatsApp.
    
    Example request:
    {
      "origin": "Koregaon Park, Pune",
      "destination": "Baner, Pune",
      "phone_numbers": ["+918767491689", "+919876543210"],
      "current_location": {"latitude": 18.5, "longitude": 73.8}
    }
    """
    try:
        sent_to = []
        failed = []
        
        for phone in request.phone_numbers:
            logger.info(f"📱 Sending SOS to {phone}")
            
            result = await whatsapp_service.send_sos_message(
                to_phone=phone,
                origin=request.origin,
                destination=request.destination,
                current_location=request.current_location
            )
            
            if result['success']:
                sent_to.append(phone)
            else:
                failed.append({
                    'phone': phone,
                    'error': result['error']
                })
        
        if sent_to:
            return SOSResponse(
                success=True,
                message=f"SOS alert sent to {len(sent_to)} contact(s)",
                sent_to=sent_to,
                failed=failed
            )
        else:
            raise HTTPException(500, f"Failed to send SOS to all contacts: {failed}")
            
    except Exception as e:
        logger.error(f"SOS endpoint error: {e}")
        raise HTTPException(500, f"Error sending SOS: {str(e)}")


@app.post("/reminders", response_model=ReminderResponse)
async def create_reminder(request: ReminderRequest):
    """📅 Schedule a reminder to be sent via WhatsApp, Email, or Both."""
    try:
        # Parse scheduled time
        try:
            scheduled_dt = datetime.fromisoformat(request.scheduled_time.replace('Z', '+00:00'))
        except ValueError:
            raise HTTPException(400, "Invalid time format. Use ISO format like '2024-12-01T15:30:00'")
        
        # Validate reminder type
        try:
            reminder_type_enum = ReminderType(request.reminder_type.lower())
        except ValueError:
            raise HTTPException(400, f"Invalid reminder_type. Must be 'whatsapp', 'email', or 'both'")
        
        # Validate scheduled time is in the future
        if scheduled_dt <= datetime.now():
            raise HTTPException(400, "Scheduled time must be in the future")
        
        # Create the reminder
        reminder = scheduler.schedule_reminder(
            message=request.message,
            recipient=request.recipient,
            reminder_type=reminder_type_enum,
            scheduled_time=scheduled_dt
        )
        
        logger.info(f"✅ Created reminder {reminder.id} for {scheduled_dt}")
        
        return ReminderResponse(
            reminder_id=reminder.id,
            message=reminder.message,
            recipient=reminder.recipient,
            reminder_type=reminder.reminder_type.value,
            scheduled_time=reminder.scheduled_time.isoformat(),
            status=reminder.status.value,
            created_at=reminder.created_at.isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating reminder: {e}")
        raise HTTPException(500, f"Failed to create reminder: {str(e)}")


@app.get("/reminders")
async def list_reminders(
    status: Optional[str] = None,
    reminder_type: Optional[str] = None
):
    """📋 List all reminders with optional filtering."""
    try:
        status_filter = ReminderStatus(status) if status else None
        type_filter = ReminderType(reminder_type) if reminder_type else None
        
        reminders = scheduler.list_reminders(status_filter, type_filter)
        
        return {
            "reminders": [
                {
                    "reminder_id": r.id,
                    "message": r.message,
                    "recipient": r.recipient,
                    "reminder_type": r.reminder_type.value,
                    "scheduled_time": r.scheduled_time.isoformat(),
                    "status": r.status.value,
                    "created_at": r.created_at.isoformat(),
                    "sent_at": r.sent_at.isoformat() if r.sent_at else None,
                    "error_message": r.error_message
                }
                for r in reminders
            ],
            "count": len(reminders)
        }
    except ValueError as e:
        raise HTTPException(400, f"Invalid filter value: {str(e)}")
    except Exception as e:
        logger.error(f"Error listing reminders: {e}")
        raise HTTPException(500, f"Failed to list reminders: {str(e)}")


@app.get("/reminders/stats")
async def get_reminder_stats():
    """📊 Get statistics about reminders."""
    try:
        stats = scheduler.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(500, f"Failed to get stats: {str(e)}")


@app.get("/reminders/{reminder_id}")
async def get_reminder(reminder_id: str):
    """🔍 Get details of a specific reminder."""
    try:
        reminder = scheduler.get_reminder(reminder_id)
        
        if not reminder:
            raise HTTPException(404, f"Reminder {reminder_id} not found")
        
        return {
            "reminder_id": reminder.id,
            "message": reminder.message,
            "recipient": reminder.recipient,
            "reminder_type": reminder.reminder_type.value,
            "scheduled_time": reminder.scheduled_time.isoformat(),
            "status": reminder.status.value,
            "created_at": reminder.created_at.isoformat(),
            "sent_at": reminder.sent_at.isoformat() if reminder.sent_at else None,
            "error_message": reminder.error_message,
            "metadata": reminder.metadata
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting reminder: {e}")
        raise HTTPException(500, f"Failed to get reminder: {str(e)}")


@app.delete("/reminders/{reminder_id}")
async def delete_reminder(reminder_id: str):
    """🗑️ Cancel or delete a reminder."""
    try:
        reminder = scheduler.get_reminder(reminder_id)
        
        if not reminder:
            raise HTTPException(404, f"Reminder {reminder_id} not found")
        
        if reminder.status == ReminderStatus.PENDING:
            cancelled = scheduler.cancel_reminder(reminder_id)
            if cancelled:
                return {
                    "message": "Reminder cancelled successfully",
                    "reminder_id": reminder_id,
                    "status": "cancelled"
                }
        
        deleted = scheduler.delete_reminder(reminder_id)
        if deleted:
            return {
                "message": "Reminder deleted successfully",
                "reminder_id": reminder_id,
                "status": "deleted"
            }
        
        raise HTTPException(500, "Failed to delete reminder")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting reminder: {e}")
        raise HTTPException(500, f"Failed to delete reminder: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

