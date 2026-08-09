# src/analysis/topic_modeler.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import os
import sys

# Add root directory to path to import settings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from config.settings import RAW_DATA_PATH, N_TOPICS, MAX_FEATURES, RANDOM_STATE

class TopicDiscoveryEngine:
    """
    Advanced topic modeling using Latent Dirichlet Allocation (LDA) 
    for content discovery and trend analysis.
    """
    def __init__(self, n_topics=N_TOPICS, max_features=MAX_FEATURES):
        self.n_topics = n_topics
        self.max_features = max_features
        self.vectorizer = CountVectorizer(max_features=self.max_features, stop_words='english')
        self.lda_model = LatentDirichletAllocation(n_components=self.n_topics, random_state=RANDOM_STATE)
        self.is_fitted = False

    def fit_transform_topics(self, filepath=RAW_DATA_PATH):
        """
        Load processed data, fit the count vectorizer and train the LDA model.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found at {filepath}.")
            
        df = pd.read_csv(filepath)
        documents = df['clean_content'].dropna().tolist()
        
        # Create count matrix
        count_matrix = self.vectorizer.fit_transform(documents)
        
        # Fit LDA
        doc_topic_dist = self.lda_model.fit_transform(count_matrix)
        self.is_fitted = True
        
        print(f"LDA Model successfully trained with {self.n_topics} topics.")
        return doc_topic_dist

    def get_top_words_per_topic(self, n_words=10):
        """
        Extract the top descriptive words for each discovered topic.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first by running fit_transform_topics().")
            
        feature_names = self.vectorizer.get_feature_names_out()
        topics_dict = {}
        
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_word_indices = topic.argsort()[:-n_words - 1:-1]
            top_words = [feature_names[i] for i in top_word_indices]
            topics_dict[f"Topic {topic_idx + 1}"] = top_words
            
        return topics_dict

if __name__ == "__main__":
    # Test script execution
    engine = TopicDiscoveryEngine(n_topics=5)
    engine.fit_transform_topics()
    print("\nTop Words per Discovered Topic:")
    top_words = engine.get_top_words_per_topic(n_words=5)
    for topic, words in top_words.items():
        print(f"{topic}: {', '.join(words)}")