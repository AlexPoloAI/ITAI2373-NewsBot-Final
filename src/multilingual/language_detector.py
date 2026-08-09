# src/multilingual/language_detector.py
from lingua import LanguageDetectorBuilder, Language

class LanguageDetector:
    """
    Detect language of this text using lingua library.
    """
    def __init__(self):
        # Build detector for all languages to ensure high accuracy
        self.detector = LanguageDetectorBuilder.from_all_languages().build()

    def get_language_profile(self, text):
        # Return unknown if this text is empty
        if not text or len(text.strip()) == 0:
            return {"primary_language": "unknown", "confidence_scores": {}}
            
        try:
            # Detect main language object using lingua
            lang = self.detector.detect_language_of(text)
            
            if lang is None:
                return {"primary_language": "unknown", "confidence_scores": {}}
            
            # Get short iso code like 'en' or 'ru'
            primary_lang = lang.iso_code_639_1.name.lower()
            
            # Return profile structure compatible with pipeline
            return {
                "primary_language": primary_lang,
                "confidence_scores": {primary_lang: 1.0}
            }
        except Exception:
            # Return unknown on any error
            return {"primary_language": "unknown", "confidence_scores": {}}

if __name__ == "__main__":
    # Test this detector with real text
    detector = LanguageDetector()
    
    print("Short text test:")
    print(detector.get_language_profile("Привет, как дела?"))
    
    news_text = (
        "Застрявшие в Персидском заливе суда могут разнести по всему миру "
        "опасные инвазивные виды водорослей и беспозвоночных, предупреждают ученые."
    )
    print("\nNews text test:")
    print(detector.get_language_profile(news_text))