from typing import List
from Services.translation_service.base import TranslationClassifier

class GlossToTextTranslationService(TranslationClassifier):
    """
    Translates a sequence of sign glosses into a punctuated natural English sentence.
    It cleans up the stream by debouncing consecutive duplicates and maps sequences to standard sentence structures.
    """
    
    def __init__(self):
        # Mapping common sign combinations to conversational English sentences
        self.translation_dictionary = {
            ("HELLO",): "Hello!",
            ("YES",): "Yes.",
            ("NO",): "No.",
            ("PLEASE",): "Please.",
            ("THANK_YOU",): "Thank you!",
            
            # Conversational pairs
            ("HELLO", "PLEASE"): "Hello, please.",
            ("HELLO", "THANK_YOU"): "Hello, thank you!",
            ("YES", "PLEASE"): "Yes, please.",
            ("NO", "THANK_YOU"): "No, thank you.",
            ("PLEASE", "THANK_YOU"): "Please, and thank you!",
            ("HELLO", "YES"): "Hello, yes.",
            ("HELLO", "NO"): "Hello, no.",
            ("YES", "THANK_YOU"): "Yes, thank you!",
            
            # Multi-word sequences
            ("HELLO", "YES", "THANK_YOU"): "Hello! Yes, thank you.",
            ("HELLO", "NO", "PLEASE"): "Hello, no please."
        }

    def _debounce_sequence(self, gloss_sequence: List[str]) -> List[str]:
        """Collapses contiguous duplicate glosses (e.g. ['YES', 'YES', 'NO'] becomes ['YES', 'NO'])."""
        debounced = []
        for gloss in gloss_sequence:
            if not gloss or gloss in ("NO_HAND", "UNKNOWN", "ERROR", "MODEL_NOT_TRAINED"):
                continue
            if not debounced or debounced[-1] != gloss:
                debounced.append(gloss)
        return debounced

    def translate(self, gloss_sequence: List[str]) -> str:
        """
        Processes and translates the gloss sequence.
        
        Args:
            gloss_sequence: List of detected sign strings.
            
        Returns:
            Punctuated natural language translation.
        """
        if not gloss_sequence:
            return ""

        # Step 1: Debounce sequential duplicates
        cleaned_sequence = self._debounce_sequence(gloss_sequence)
        
        if not cleaned_sequence:
            return ""

        # Step 2: Convert to immutable tuple for dictionary lookup
        key = tuple(cleaned_sequence)
        
        # Step 3: Lookup or fall back to dynamic sentence generation
        if key in self.translation_dictionary:
            return self.translation_dictionary[key]
            
        # Dynamic fallback: Capitalize first word, replace underscores with spaces, separate with commas, append period
        formatted_words = []
        for i, word in enumerate(cleaned_sequence):
            word_clean = word.replace("_", " ").lower()
            if i == 0:
                word_clean = word_clean.capitalize()
            formatted_words.append(word_clean)
            
        sentence = ", ".join(formatted_words)
        if not sentence.endswith((".", "!", "?")):
            sentence += "."
            
        return sentence
