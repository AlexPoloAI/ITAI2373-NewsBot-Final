# src/conversation/query_processor.py
import os
import sys

# Add root folder to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.analysis.classifier import AdvancedNewsClassifier
from src.language_models.summarizer import TextSummarizer
from src.analysis.topic_modeler import TopicDiscoveryEngine
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import TextTranslator
from src.analysis.sentiment_analyzer import AdvancedSentimentAnalyzer
from src.analysis.ner_extractor import AdvancedEntityExtractor
from src.conversation.intent_classifier import IntentClassifier
from src.analysis.advanced_analyzer import AdvancedAnalyzer

class NewsBotQueryProcessor:
    """
    Process user query with all modules.
    """
    def __init__(self):
        print("Start NewsBot Engine...")
        self.classifier = AdvancedNewsClassifier()
        try:
            self.classifier.train()
        except Exception as e:
            print(f"Warning: {e}")
                
        self.summarizer = TextSummarizer()
        self.topic_engine = TopicDiscoveryEngine()
        self.lang_detector = LanguageDetector()
        self.translator = TextTranslator()
        self.sentiment_analyzer = AdvancedSentimentAnalyzer()
        self.entity_extractor = AdvancedEntityExtractor()
        
        # Load new advanced modules
        self.intent_classifier = IntentClassifier()
        self.advanced_analyzer = AdvancedAnalyzer()

    def process_query(self, text_input):
        # Check user intent
        user_intent = self.intent_classifier.predict_intent(text_input)

        # Detect input language
        lang_profile = self.lang_detector.get_language_profile(text_input)
        primary_lang = lang_profile.get("primary_language", "en")
        
        # Translate text to English to run ML models
        processing_text = text_input
        if primary_lang not in ['en', 'unknown']:
            processing_text = self.translator.to_english(text_input)
                
        # Run core analytics
        classification = self.classifier.predict_with_confidence(processing_text)
        summary_en = self.summarizer.summarize(processing_text, max_sentences=2)
        sentiment = self.sentiment_analyzer.analyze_sentiment(processing_text)
        entities = self.entity_extractor.extract_entities(processing_text)
        
        # Run Transformer analytics
        bert_sentiment = self.advanced_analyzer.get_bert_sentiment(processing_text)
        bias_result = self.advanced_analyzer.detect_bias(processing_text)
        
        # Translate summary to native language
        final_summary = summary_en
        if primary_lang not in ['en', 'unknown']:
            final_summary = self.translator.translate(summary_en, target_lang=primary_lang)
                
        return {
            "intent": user_intent,
            "source_language": primary_lang,
            "category": classification["predicted_category"],
            "confidence": classification["confidence"],
            "sentiment": sentiment,
            "entities": entities,
            "bert_sentiment": bert_sentiment,
            "bias": bias_result,
            "summary": final_summary if final_summary else text_input
        }

if __name__ == "__main__":
    # Test complete multi-module pipeline
    processor = NewsBotQueryProcessor()
    test_text = "Застрявшие в Персидском заливе суда могут распространить опасные инвазивные виды."
    
    print("\nProcessing test query...")
    output = processor.process_query(test_text)
    
    for key, value in output.items():
        print(f"- {key}: {value}")