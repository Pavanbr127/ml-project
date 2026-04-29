import pickle
import numpy as np
from textblob import TextBlob
from scipy.sparse import hstack
import os

class FakeReviewPredictor:
    def __init__(self, model_dir='../models'):
        self.model = None
        self.vectorizer = None
        self.scaler = None
        
        # Load models if they exist
        model_path = os.path.join(model_dir, 'best_model.pkl')
        vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        
        if os.path.exists(model_path) and os.path.exists(vectorizer_path) and os.path.exists(scaler_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
                
    def is_loaded(self):
        return self.model is not None and self.vectorizer is not None and self.scaler is not None
        
    def get_sentiment(self, text):
        return TextBlob(text).sentiment.polarity
        
    def extract_suspicious_words(self, text):
        # Extremely basic explainability: highlight words that are in top TF-IDF or simple heuristics
        # In a real scenario, use SHAP or LIME. Here we just find highly polar or repeated words.
        words = text.lower().split()
        suspicious = []
        for word in words:
            if words.count(word) > 3 or word in ['best', 'worst', 'amazing', 'terrible', 'scam', 'fake', 'awesome', 'awful']:
                if word not in suspicious:
                    suspicious.append(word)
        return suspicious

    def predict(self, review_text, review_count=None, rating_deviation=None, verified_purchase=None):
        if not self.is_loaded():
            raise Exception("Model not loaded. Train the model first.")
            
        # Defaults if metadata not provided (use average/neutral values)
        review_count = review_count if review_count is not None else 10
        rating_deviation = rating_deviation if rating_deviation is not None else 0.5
        verified_purchase = verified_purchase if verified_purchase is not None else 1
        
        sentiment = self.get_sentiment(review_text)
        text_length = len(review_text)
        
        # Vectorize text
        X_text = self.vectorizer.transform([review_text])
        
        # Scale behavior features
        X_behavior = np.array([[review_count, rating_deviation, verified_purchase, sentiment, text_length]])
        X_behavior_scaled = self.scaler.transform(X_behavior)
        
        # Combine
        X_combined = hstack([X_text, X_behavior_scaled])
        
        # Predict
        # Check if the model has predict_proba
        prediction = self.model.predict(X_combined)[0]
        
        try:
            probabilities = self.model.predict_proba(X_combined)[0]
            confidence = probabilities[prediction]
        except:
            # Fallback if model doesn't support proba (unlikely for LR/RF, but safe)
            confidence = 1.0
            
        result = "Fake Review" if prediction == 1 else "Genuine Review"
        suspicious_words = self.extract_suspicious_words(review_text) if prediction == 1 else []
        
        return {
            "prediction": result,
            "confidence": round(float(confidence) * 100, 2),
            "sentiment_score": round(float(sentiment), 2),
            "suspicious_words": suspicious_words,
            "is_fake": bool(prediction == 1)
        }
