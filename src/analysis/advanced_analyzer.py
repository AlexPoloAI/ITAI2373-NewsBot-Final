# src/analysis/advanced_analyzer.py
import os
from transformers import pipeline

class AdvancedAnalyzer:
    """
    Use deep learning models from local project folder.
    """
    def __init__(self):
        # Set paths to local models directory
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
        self.bert_path = os.path.join(base_dir, 'models', 'distilbert')
        self.bart_path = os.path.join(base_dir, 'models', 'bart_mnli')
        
        # Keep models empty at start
        self._bert_classifier = None
        self._bias_detector = None

    @property
    def bert_classifier(self):
        # Load local BERT model if available, else download online
        if self._bert_classifier is None:
            source = self.bert_path if os.path.exists(self.bert_path) else "distilbert-base-uncased-finetuned-sst-2-english"
            print(f"Loading BERT from: {source}")
            self._bert_classifier = pipeline("text-classification", model=source)
        return self._bert_classifier

    @property
    def bias_detector(self):
        # Load local BART model if available, else download online
        if self._bias_detector is None:
            source = self.bart_path if os.path.exists(self.bart_path) else "facebook/bart-large-mnli"
            print(f"Loading BART from: {source}")
            self._bias_detector = pipeline("zero-shot-classification", model=source)
        return self._bias_detector

    def get_bert_sentiment(self, text):
        # Return empty data if text is empty
        if not text:
            return {"label": "Unknown", "score": 0.0}
            
        short_text = text[:512]
        result = self.bert_classifier(short_text)[0]
        
        return {
            "label": result['label'], 
            "score": round(result['score'], 4)
        }

    def detect_bias(self, text):
        # Return empty data if text is empty
        if not text:
            return {"bias_label": "Unknown", "score": 0.0}
            
        short_text = text[:512]
        labels = ["biased", "objective", "neutral"]
        
        result = self.bias_detector(short_text, labels)
        top_label = result['labels'][0]
        top_score = result['scores'][0]
        
        return {
            "bias_label": top_label, 
            "score": round(top_score, 4)
        }

if __name__ == "__main__":
    # Test local analyzer pipeline
    print("=== Testing Local Advanced Analyzer ===")
    analyzer = AdvancedAnalyzer()
    sample_text = "This intelligence system evaluates news articles locally."
    
    print("Running sentiment test...")
    print(analyzer.get_bert_sentiment(sample_text))