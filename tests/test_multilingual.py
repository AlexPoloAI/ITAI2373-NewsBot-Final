# tests/test_multilingual.py
import sys
import os

# Add root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import TextTranslator

def test_multilingual_modules():
    # Initialize detector and translator
    detector = LanguageDetector()
    translator = TextTranslator()
    
    # Test sample in Russian
    text_ru = "Застрявшие в Персидском заливе суда могут разнести опасные инвазивные виды."
    
    # Verify language detection
    profile = detector.get_language_profile(text_ru)
    print("Language profile test:", profile)
    assert profile["primary_language"] == "ru", "Language detection failed!"
    
    # Verify translation to English
    translated_en = translator.to_english(text_ru)
    print("Translation test:", translated_en)
    assert len(translated_en) > 0, "Translation returned empty string!"
    
    print("All multilingual tests passed successfully!")

if __name__ == "__main__":
    test_multilingual_modules()