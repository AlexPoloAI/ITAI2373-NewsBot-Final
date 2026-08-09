# src/multilingual/translator.py
from deep_translator import GoogleTranslator

class TextTranslator:
    """
    Translate text between native language and English.
    """
    def __init__(self):
        # Create translator to English
        self.to_en_translator = GoogleTranslator(source='auto', target='en')

    def to_english(self, text):
        # Check for empty text
        if not text or len(text.strip()) == 0:
            return text
            
        # Translate text to English
        return self.to_en_translator.translate(text)

    def translate(self, text, target_lang):
        # Return text if language is English
        if target_lang == 'en':
            return text
            
        # Translate text to target language
        custom_translator = GoogleTranslator(source='en', target=target_lang)
        return custom_translator.translate(text)

if __name__ == "__main__":
    # Test this translator
    translator = TextTranslator()
    print(translator.to_english("Глобальные технологические рынки демонстрируют рост."))