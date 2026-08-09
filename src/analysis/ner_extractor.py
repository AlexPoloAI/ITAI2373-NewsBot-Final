# src/analysis/ner_extractor.py
import spacy

class AdvancedEntityExtractor:
    """
    Extract named entities and map basic relationships using spaCy.
    """
    def __init__(self, model_name="en_core_web_sm"):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            import os
            os.system(f"python -m spacy download {model_name}")
            self.nlp = spacy.load(model_name)

    def extract_entities(self, text):
        # Return empty list if text is empty
        if not text or len(text.strip()) == 0:
            return []
        
        doc = self.nlp(text)
        entities = []
        
        # Extract named entities with labels
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "description": spacy.explain(ent.label_)
            })
            
        return entities

    def extract_relationships(self, text):
        # Return empty list if text is empty
        if not text or len(text.strip()) == 0:
            return []
        
        doc = self.nlp(text)
        relationships = []
        
        # Find entities in sentences for basic relationship mapping
        for sent in doc.sents:
            ents = [ent.text for ent in sent.ents]
            if len(ents) >= 2:
                relationships.append({
                    "sentence": sent.text,
                    "entities_involved": ents
                })
                
        return relationships

if __name__ == "__main__":
    # Test entity extractor
    extractor = AdvancedEntityExtractor()
    sample_text = "Apple Inc. CEO Tim Cook announced new products in California."
    print("Entities:", extractor.extract_entities(sample_text))
    print("Relationships:", extractor.extract_relationships(sample_text))