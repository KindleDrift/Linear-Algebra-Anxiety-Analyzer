from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
import numpy as np
import pickle
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Anxiety Level Prediction API",
    description="Predict anxiety levels (1-10) using linear algebra-based regression",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


MODEL = None
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"

TEMPLATES_DIR = Path(__file__).parent / "static" / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class AnxietyFeatures(BaseModel):
    """Input features for anxiety prediction"""
    # Demographic
    age: float = Field(..., ge=0, le=120, description="Age in years")
    gender: str = Field(..., description="Gender: Male, Female, or Other")
    
    # Lifestyle
    sleep_hours: float = Field(..., ge=0, le=24, description="Average sleep hours per day")
    physical_activity: float = Field(..., ge=0, description="Physical activity hours per week")
    caffeine_intake: float = Field(..., ge=0, description="Caffeine intake in mg/day")
    alcohol_consumption: float = Field(..., ge=0, description="Alcohol drinks per week")
    diet_quality: float = Field(..., ge=1, le=10, description="Diet quality (1-10)")
    
    # Health factors
    stress_level: float = Field(..., ge=1, le=10, description="Self-reported stress level (1-10)")
    heart_rate: float = Field(..., ge=40, le=200, description="Heart rate in bpm")
    breathing_rate: float = Field(..., ge=8, le=40, description="Breathing rate breaths/min")
    sweating_level: float = Field(..., ge=1, le=5, description="Sweating level (1-5)")
    
    # Medical history
    smoking: str = Field(..., description="Smoking status: Yes or No")
    family_history_anxiety: str = Field(..., description="Family history of anxiety: Yes or No")
    dizziness: str = Field(..., description="Experiencing dizziness: Yes or No")
    medication: str = Field(..., description="Currently on medication: Yes or No")
    recent_major_life_event: str = Field(..., description="Recent major life event: Yes or No")
    therapy_sessions: float = Field(..., ge=0, description="Therapy sessions per month")
    
    @field_validator('gender')
    def validate_gender(cls, v):
        if v not in ['Male', 'Female', 'Other']:
            raise ValueError('Gender must be Male, Female, or Other')
        return v
    
    @field_validator('smoking', 'family_history_anxiety', 'dizziness', 'medication', 'recent_major_life_event')
    def validate_binary(cls, v):
        if v not in ['Yes', 'No']:
            raise ValueError('Must be Yes or No')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "age": 28,
                "gender": "Female",
                "sleep_hours": 6.5,
                "physical_activity": 3.0,
                "caffeine_intake": 200,
                "alcohol_consumption": 2,
                "diet_quality": 7,
                "stress_level": 8,
                "heart_rate": 85,
                "breathing_rate": 18,
                "sweating_level": 3,
                "smoking": "No",
                "family_history_anxiety": "Yes",
                "dizziness": "No",
                "medication": "No",
                "recent_major_life_event": "Yes",
                "therapy_sessions": 2
            }
        }


class PredictionResponse(BaseModel):
    """Response model for anxiety prediction"""
    anxiety_level: float = Field(..., description="Predicted anxiety level (1-10)")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="95% confidence interval")
    timestamp: str = Field(..., description="Prediction timestamp")
    interpretation: str = Field(..., description="Human-readable interpretation")


class ModelInfo(BaseModel):
    """Information about the loaded model"""
    model_loaded: bool
    model_metrics: Optional[Dict[str, Any]] = None


def load_model():
    """Load the baseline model from artifacts directory"""
    global MODEL
    
    model_path = ARTIFACTS_DIR / "anxiety_regression.pkl"
    if model_path.exists():
        try:
            with open(model_path, 'rb') as f:
                MODEL = pickle.load(f)
            logger.info(f"✓ Model loaded from {model_path}")
            logger.info(f"  Test R²: {MODEL['test_metrics']['r2']:.4f}")
            logger.info(f"  Test RMSE: {MODEL['test_metrics']['rmse']:.4f}")
        except Exception as e:
            logger.error(f"✗ Failed to load model: {e}")
    else:
        logger.warning(f"⚠ Model not found at {model_path}")
        logger.warning("Please train the model first by running the notebook")


def encode_features(features: AnxietyFeatures) -> np.ndarray:
    """
    Convert input features to the format expected by the model.
    
    Returns:
    --------
    feature_vector : ndarray
        Feature vector (without bias term)
    """
    # Binary mappings
    gender_map = {'Male': 1, 'Female': 0, 'Other': 0.5}
    binary_map = {'Yes': 1, 'No': 0}
    
    # Create feature vector in the correct order (must match training data)
    feature_vector = np.array([
        features.age,
        features.sleep_hours,
        features.physical_activity,
        features.caffeine_intake,
        features.alcohol_consumption,
        features.stress_level,
        features.heart_rate,
        features.breathing_rate,
        features.sweating_level,
        features.therapy_sessions,
        features.diet_quality,
        gender_map[features.gender],
        binary_map[features.smoking],
        binary_map[features.family_history_anxiety],
        binary_map[features.dizziness],
        binary_map[features.medication],
        binary_map[features.recent_major_life_event]
    ])
    
    return feature_vector


def predict_anxiety(features: AnxietyFeatures) -> Dict[str, Any]:
    """
    Predict anxiety level using the loaded model.
    
    Parameters:
    -----------
    features : AnxietyFeatures
        Input features
    
    Returns:
    --------
    result : dict
        Prediction results including anxiety level and metadata
    """
    if MODEL is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not available. Please train the model first by running the notebooks."
        )
    
    # Encode features
    X = encode_features(features)
    
    # Make prediction
    theta = MODEL['theta']
    anxiety_level = float(X @ theta)
    
    # Clip to valid range [1, 10]
    anxiety_level = np.clip(anxiety_level, 1.0, 10.0)
    
    # Calculate approximate confidence interval (using RMSE as proxy)
    rmse = MODEL['test_metrics']['rmse']
    confidence_interval = {
        'lower': max(1.0, anxiety_level - 1.96 * rmse),
        'upper': min(10.0, anxiety_level + 1.96 * rmse)
    }
    
    # Interpretation
    if anxiety_level <= 3:
        interpretation = "Low anxiety - minimal impact on daily functioning"
    elif anxiety_level <= 5:
        interpretation = "Mild anxiety - manageable with self-care strategies"
    elif anxiety_level <= 7:
        interpretation = "Moderate anxiety - may benefit from professional support"
    elif anxiety_level <= 8.5:
        interpretation = "High anxiety - professional intervention recommended"
    else:
        interpretation = "Severe anxiety - immediate professional help strongly recommended"
    
    return {
        'anxiety_level': anxiety_level,
        'confidence_interval': confidence_interval,
        'interpretation': interpretation,
        'timestamp': datetime.now().isoformat()
    }


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting Anxiety Level Prediction API...")
    load_model()
    logger.info("API ready to accept requests!")


@app.get("/info", tags=["Info"])
async def info():
    """Root endpoint with API information"""
    return {
        "message": "Anxiety Level Prediction API",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
        "endpoints": {
            "predict": "/predict",
            "model_info": "/model/info",
            "features": "/model/features",
            "web_interface": "/"
        }
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(features: AnxietyFeatures):
    """
    Predict anxiety level for a single sample.
    
    Parameters:
    -----------
    features : AnxietyFeatures
        Input features describing the individual
    
    Returns:
    --------
    PredictionResponse
        Predicted anxiety level with confidence interval and interpretation
    """
    try:
        result = predict_anxiety(features)
        
        return PredictionResponse(
            anxiety_level=round(result['anxiety_level'], 2),
            confidence_interval=result['confidence_interval'],
            timestamp=result['timestamp'],
            interpretation=result['interpretation']
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    """Get information about the loaded model"""
    model_metrics = None
    
    if MODEL:
        model_metrics = {
            'model_type': MODEL.get('model_type', 'linear_regression'),
            'test_r2': MODEL['test_metrics']['r2'],
            'test_rmse': MODEL['test_metrics']['rmse'],
            'test_mae': MODEL['test_metrics']['mae'],
            'n_features': MODEL['n_features'],
            'trained_on': MODEL.get('trained_on')
        }
    
    return ModelInfo(
        model_loaded=MODEL is not None,
        model_metrics=model_metrics
    )


@app.get("/model/features", tags=["Model"])
async def get_features():
    """Get list of required features and their descriptions"""
    return {
        "required_features": [
            {"name": "age", "type": "float", "range": "0-120", "description": "Age in years"},
            {"name": "gender", "type": "string", "values": ["Male", "Female", "Other"], "description": "Gender"},
            {"name": "sleep_hours", "type": "float", "range": "0-24", "description": "Average sleep hours per day"},
            {"name": "physical_activity", "type": "float", "range": "0+", "description": "Physical activity hours per week"},
            {"name": "caffeine_intake", "type": "float", "range": "0+", "description": "Caffeine intake in mg/day"},
            {"name": "alcohol_consumption", "type": "float", "range": "0+", "description": "Alcohol drinks per week"},
            {"name": "diet_quality", "type": "float", "range": "1-10", "description": "Diet quality score"},
            {"name": "stress_level", "type": "float", "range": "1-10", "description": "Self-reported stress level"},
            {"name": "heart_rate", "type": "float", "range": "40-200", "description": "Heart rate in bpm"},
            {"name": "breathing_rate", "type": "float", "range": "8-40", "description": "Breathing rate breaths/min"},
            {"name": "sweating_level", "type": "float", "range": "1-5", "description": "Sweating level"},
            {"name": "smoking", "type": "string", "values": ["Yes", "No"], "description": "Smoking status"},
            {"name": "family_history_anxiety", "type": "string", "values": ["Yes", "No"], "description": "Family history of anxiety"},
            {"name": "dizziness", "type": "string", "values": ["Yes", "No"], "description": "Experiencing dizziness"},
            {"name": "medication", "type": "string", "values": ["Yes", "No"], "description": "Currently on medication"},
            {"name": "recent_major_life_event", "type": "string", "values": ["Yes", "No"], "description": "Recent major life event"},
            {"name": "therapy_sessions", "type": "float", "range": "0+", "description": "Therapy sessions per month"}
        ],
        "total_features": 17
    }


@app.get("/", response_class=HTMLResponse, tags=["Web Interface"])
async def web_form(request: Request):
    """
    Render the web form for anxiety prediction.
    
    Returns an HTML page with a form to input anxiety-related features.
    """
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/result", response_class=HTMLResponse, tags=["Web Interface"])
async def web_predict(
    request: Request,
    age: float = Form(...),
    gender: str = Form(...),
    sleep_hours: float = Form(...),
    physical_activity: float = Form(...),
    caffeine_intake: float = Form(...),
    alcohol_consumption: float = Form(...),
    diet_quality: float = Form(...),
    stress_level: float = Form(...),
    heart_rate: float = Form(...),
    breathing_rate: float = Form(...),
    sweating_level: float = Form(...),
    smoking: str = Form(...),
    family_history_anxiety: str = Form(...),
    dizziness: str = Form(...),
    medication: str = Form(...),
    recent_major_life_event: str = Form(...),
    therapy_sessions: float = Form(...)
):
    """
    Handle form submission and return results in the same page.
    
    Accepts form data, makes a prediction, and renders the template with results.
    """
    try:
        # Create AnxietyFeatures object from form data
        features = AnxietyFeatures(
            age=age,
            gender=gender,
            sleep_hours=sleep_hours,
            physical_activity=physical_activity,
            caffeine_intake=caffeine_intake,
            alcohol_consumption=alcohol_consumption,
            diet_quality=diet_quality,
            stress_level=stress_level,
            heart_rate=heart_rate,
            breathing_rate=breathing_rate,
            sweating_level=sweating_level,
            smoking=smoking,
            family_history_anxiety=family_history_anxiety,
            dizziness=dizziness,
            medication=medication,
            recent_major_life_event=recent_major_life_event,
            therapy_sessions=therapy_sessions
        )
        
        # Get prediction
        prediction = predict_anxiety(features)
        
        # Prepare result data for template
        result = {
            'anxiety_level': round(prediction['anxiety_level'], 2),
            'interpretation': prediction['interpretation'],
            'confidence_interval': prediction.get('confidence_interval', {}),
            'timestamp': prediction['timestamp']
        }
        
        # Render template with result
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": result,
                # Pass back form data to repopulate if needed
                "form_data": {
                    "age": age,
                    "gender": gender,
                    "sleep_hours": sleep_hours,
                    "physical_activity": physical_activity,
                    "caffeine_intake": caffeine_intake,
                    "alcohol_consumption": alcohol_consumption,
                    "diet_quality": diet_quality,
                    "stress_level": stress_level,
                    "heart_rate": heart_rate,
                    "breathing_rate": breathing_rate,
                    "sweating_level": sweating_level,
                    "smoking": smoking,
                    "family_history_anxiety": family_history_anxiety,
                    "dizziness": dizziness,
                    "medication": medication,
                    "recent_major_life_event": recent_major_life_event,
                    "therapy_sessions": therapy_sessions
                }
            }
        )
        
    except ValueError as e:
        # Handle validation errors
        error_message = f"Validation Error: {str(e)}"
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": error_message
            }
        )
    except Exception as e:
        # Handle other errors
        logger.error(f"Error in web prediction: {str(e)}")
        error_message = f"Prediction Error: {str(e)}"
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": error_message
            }
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)