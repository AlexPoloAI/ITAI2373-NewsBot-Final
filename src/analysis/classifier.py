# src/analysis/classifier.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import sys

# Add root directory to path to import settings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config.settings import RAW_DATA_PATH, MAX_FEATURES, RANDOM_STATE

class AdvancedNewsClassifier:
    """
    Advanced news classifier with confidence scoring using Logistic Regression and TF-IDF.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words='english')
        self.model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        self.is_trained = False

    def load_and_prepare_data(self, filepath=RAW_DATA_PATH):
        """
        Load dataset, handle missing values, and split into train/test sets.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found at {filepath}.")
            
        df = pd.read_csv(filepath)
        df = df.dropna(subset=['clean_content', 'category'])
        
        X = df['clean_content']
        y = df['category']
        
        return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    def train(self):
        """
        Train the TF-IDF vectorizer and Logistic Regression classifier.
        """
        X_train, X_test, y_train, y_test = self.load_and_prepare_data()
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        self.model.fit(X_train_vec, y_train)
        self.is_trained = True
        
        predictions = self.model.predict(X_test_vec)
        acc = accuracy_score(y_test, predictions)
        
        print(f"Classifier trained successfully. Test Accuracy: {acc:.4f}")
        return acc

    def predict_with_confidence(self, text):
        """
        Predict category and return confidence scores for all classes.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
            
        text_vec = self.vectorizer.transform([text])
        prediction = self.model.predict(text_vec)[0]
        probabilities = self.model.predict_proba(text_vec)[0]
        
        confidence = max(probabilities)
        classes = self.model.classes_
        class_probs = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
        
        return {
            "predicted_category": prediction,
            "confidence": float(confidence),
            "all_probabilities": class_probs
        }

if __name__ == "__main__":
    classifier = AdvancedNewsClassifier()
    classifier.train()
    
    sample_text = "tech stocks grow rapidly as artificial intelligence software updates launch"
    result = classifier.predict_with_confidence(sample_text)
    print("Prediction test result:", result)