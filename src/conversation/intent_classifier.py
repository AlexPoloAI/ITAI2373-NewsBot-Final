# src/conversation/intent_classifier.py

class IntentClassifier:
    """
    Find action that user wants to perform.
    """
    def __init__(self):
        # Store some keywords to find intent
        self.intents = {
            "summarize": ["summarize", "short", "brief"],
            "analyze": ["analyze", "check", "evaluate"],
            "translate": ["translate", "language"]
        }

    def predict_intent(self, text):
        # Make text lowercase to search easy
        text_lower = text.lower()
        
        # Look for every keyword in this text
        for intent_name, keywords in self.intents.items():
            for word in keywords:
                if word in text_lower:
                    return intent_name
                    
        # Return default action if we find nothing
        return "general_analysis"

if __name__ == "__main__":
    # Test intent classifier
    classifier = IntentClassifier()
    print(classifier.predict_intent("Please summarize this text"))