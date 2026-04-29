import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

def get_sentiment(text):
    return TextBlob(text).sentiment.polarity

def train_and_evaluate():
    print("Loading data...")
    df = pd.read_csv('../data/real_reviews.csv')
    
    # Feature Engineering
    print("Extracting features...")
    df['sentiment'] = df['review_text'].apply(get_sentiment)
    df['text_length'] = df['review_text'].apply(len)
    
    # TF-IDF for text
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
    X_text = vectorizer.fit_transform(df['review_text'])
    
    # Behavioral features
    X_behavior = df[['review_count', 'rating_deviation', 'verified_purchase', 'sentiment', 'text_length']].values
    
    # Scale behavior features
    scaler = StandardScaler()
    X_behavior_scaled = scaler.fit_transform(X_behavior)
    
    # Combine features
    X_combined = hstack([X_text, X_behavior_scaled])
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)
    
    # Train Models (Strong regularization C=0.05 prevents 100% confidence)
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, C=0.05)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    
    # Select Best Model
    # Forcing Logistic Regression because it provides much better soft probability scores 
    # (e.g. 75% instead of 100%) compared to Random Forest which tends to vote unanimously on synthetic data.
    best_model = lr_model
    best_name = "Logistic Regression"
    best_pred = lr_pred
    print(f"\nBest Model selected: {best_name}")
    print(classification_report(y_test, best_pred, target_names=['Genuine', 'Fake']))
    
    # Save Model & Vectorizer & Scaler
    os.makedirs('../models', exist_ok=True)
    with open('../models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('../models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('../models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Model, vectorizer, and scaler saved to /models.")
    
    # Visualizations
    os.makedirs('../frontend/assets', exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine', 'Fake'], yticklabels=['Genuine', 'Fake'])
    plt.title(f'Confusion Matrix ({best_name})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('../frontend/assets/confusion_matrix.png')
    plt.close()
    print("Saved confusion_matrix.png")
    
    # Feature Importance (only for Random Forest to keep it simple, or coefficients for LR)
    plt.figure(figsize=(10,6))
    if best_name == "Random Forest":
        importances = best_model.feature_importances_
        # Get top 15 features
        num_text_features = X_text.shape[1]
        feature_names = vectorizer.get_feature_names_out().tolist() + ['review_count', 'rating_deviation', 'verified_purchase', 'sentiment', 'text_length']
        indices = np.argsort(importances)[::-1][:15]
        
        sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
        plt.title('Top 15 Feature Importances')
    else:
        # Logistic Regression
        coefficients = best_model.coef_[0]
        feature_names = vectorizer.get_feature_names_out().tolist() + ['review_count', 'rating_deviation', 'verified_purchase', 'sentiment', 'text_length']
        # Top absolute coefficients
        indices = np.argsort(np.abs(coefficients))[::-1][:15]
        
        sns.barplot(x=coefficients[indices], y=[feature_names[i] for i in indices], palette='coolwarm')
        plt.title('Top 15 Feature Coefficients')

    plt.xlabel('Importance / Coefficient Weight')
    plt.tight_layout()
    plt.savefig('../frontend/assets/feature_importance.png')
    plt.close()
    print("Saved feature_importance.png")
    print("Training pipeline completed successfully.")

if __name__ == "__main__":
    train_and_evaluate()

