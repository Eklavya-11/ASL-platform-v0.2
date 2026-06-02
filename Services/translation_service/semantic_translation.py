import numpy as np
from typing import List, Optional
import logging

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    SentenceTransformer = None
    cosine_similarity = None

logger = logging.getLogger(__name__)

class SemanticTranslationService:
    """
    A service that maps spoken/written English to the most semantically
    similar ASL sign available in the database using sentence embeddings.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.supported_signs = ["HELLO", "YES", "NO", "PLEASE", "THANK_YOU"]
        self.model = None
        self.sign_embeddings = None
        
        if SentenceTransformer is None:
            logger.warning("sentence-transformers or scikit-learn is not installed. Semantic translation will fall back to exact matching.")
            return

        try:
            logger.info(f"Loading semantic model: {model_name}")
            self.model = SentenceTransformer(model_name)
            
            # Precompute embeddings for all supported signs
            logger.info("Precomputing sign embeddings...")
            # Use natural language equivalents for better matching
            nl_signs = [sign.replace("_", " ").lower() for sign in self.supported_signs]
            self.sign_embeddings = self.model.encode(nl_signs)
            logger.info("Semantic model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load semantic model: {e}")

    def get_closest_sign(self, text: str, threshold: float = 0.5) -> Optional[str]:
        """
        Given an English word or phrase, returns the closest supported ASL sign.
        If similarity is below threshold, returns None (no match).
        """
        # Fallback to exact matching if model failed to load
        if self.model is None or self.sign_embeddings is None:
            text_upper = text.upper().replace(" ", "_")
            if text_upper in self.supported_signs:
                return text_upper
            return None

        # Create embedding for input text
        text_emb = self.model.encode([text.lower()])
        
        # Calculate cosine similarity against all sign embeddings
        similarities = cosine_similarity(text_emb, self.sign_embeddings)[0]
        
        # Find best match
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= threshold:
            logger.info(f"Matched '{text}' to '{self.supported_signs[best_idx]}' with score {best_score:.2f}")
            return self.supported_signs[best_idx]
        
        logger.info(f"No match found for '{text}'. Best score: {best_score:.2f} (Threshold: {threshold})")
        return None

    def translate_sentence_to_signs(self, sentence: str) -> List[str]:
        """
        Splits a sentence into words and tries to find a sign for each.
        This is a rudimentary Text-to-Sign pipeline.
        """
        words = sentence.split()
        signs = []
        for word in words:
            # Strip punctuation
            clean_word = ''.join(char for char in word if char.isalnum())
            if not clean_word:
                continue
            
            match = self.get_closest_sign(clean_word)
            if match:
                signs.append(match)
        
        return signs
