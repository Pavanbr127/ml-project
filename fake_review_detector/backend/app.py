from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
from predictor import FakeReviewPredictor

app = FastAPI(title="Fake Review Detection API")

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
try:
    predictor = FakeReviewPredictor()
except Exception as e:
    print(f"Warning: Predictor failed to load on startup: {e}")
    predictor = None

class ReviewRequest(BaseModel):
    review_text: str
    review_count: Optional[int] = None
    rating_deviation: Optional[float] = None
    verified_purchase: Optional[int] = None

@app.get("/health")
def health_check():
    if predictor and predictor.is_loaded():
        return {"status": "healthy", "model_loaded": True}
    return {"status": "degraded", "model_loaded": False, "message": "Model not loaded"}

@app.post("/predict")
def predict(request: ReviewRequest):
    if not predictor or not predictor.is_loaded():
        raise HTTPException(status_code=503, detail="Model is not loaded. Train the model first.")
        
    if not request.review_text or len(request.review_text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Review text cannot be empty")
        
    try:
        result = predictor.predict(
            review_text=request.review_text,
            review_count=request.review_count,
            rating_deviation=request.rating_deviation,
            verified_purchase=request.verified_purchase
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
