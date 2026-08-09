# src/analysis/sentiment_analyzer.py
from textblob import TextBlob

class AdvancedSentimentAnalyzer:
    """
    Analyze sentiment polarity and subjectivity of text.
    """
    def __init__(self):
        pass

    def analyze_sentiment(self, text):
        # Return neutral if text is empty
        if not text or len(text.strip()) == 0:
            return {"sentiment": "Neutral", "polarity": 0.0, "subjectivity": 0.0}
        
        # Create TextBlob object
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment category based on polarity
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        return {
            "sentiment": sentiment,
            "polarity": round(polarity, 4),
            "subjectivity": round(subjectivity, 4)
        }

if __name__ == "__main__":
    # Test sentiment analyzer
    analyzer = AdvancedSentimentAnalyzer()
    print(analyzer.analyze_sentiment("This is a fantastic and wonderful development!"))