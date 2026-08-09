# src/language_models/summarizer.py
import spacy
from collections import Counter
from string import punctuation

class TextSummarizer:
    """
    Extractive text summarizer using spaCy for tokenization, 
    frequency analysis, and sentence scoring.
    """
    def __init__(self, model_name="en_core_web_sm"):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            import os
            os.system(f"python -m spacy download {model_name}")
            self.nlp = spacy.load(model_name)

    def summarize(self, text, max_sentences=3):
        """
        Extract the most important sentences based on word frequency scoring.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]
        
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        # Tokenize and compute word frequencies excluding stopwords and punctuation
        words = [
            token.text.lower() for token in doc 
            if not token.is_stop and not token.is_punct and token.is_alpha
        ]
        
        word_frequencies = Counter(words)
        
        if word_frequencies:
            max_frequency = max(word_frequencies.values())
            for word in word_frequencies:
                word_frequencies[word] = word_frequencies[word] / max_frequency

        # Score sentences based on word weights
        sentence_scores = {}
        for sent in doc.sents:
            for token in sent:
                if token.text.lower() in word_frequencies:
                    if sent.text not in sentence_scores:
                        sentence_scores[sent.text] = word_frequencies[token.text.lower()]
                    else:
                        sentence_scores[sent.text] += word_frequencies[token.text.lower()]

        # Select top-scoring sentences
        import heapq
        summary_sentences = heapq.nlargest(max_sentences, sentence_scores, key=sentence_scores.get)
        
        # Restore original order of sentences appearance in the text
        ordered_summary = [sent for sent in sentences if sent in summary_sentences]
        
        return " ".join(ordered_summary)

if __name__ == "__main__":
    summarizer = TextSummarizer()
    sample_article = (
        "Artificial intelligence software updates are transforming the technology sector rapidly. "
        "Engineers report significant improvements in processing capabilities and efficiency. "
        "Market analysts predict massive growth in enterprise adoption over the coming fiscal year. "
        "Meanwhile, regulatory bodies discuss new compliance frameworks to ensure data security."
    )
    print("Original Text Length:", len(sample_article))
    print("Summary:", summarizer.summarize(sample_article, max_sentences=2))