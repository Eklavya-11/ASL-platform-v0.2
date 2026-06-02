from abc import ABC, abstractmethod
from typing import List

class TranslationClassifier(ABC):
    """Abstract Base Class for translating a sequence of recognized sign glosses into standard English sentences."""
    
    @abstractmethod
    def translate(self, gloss_sequence: List[str]) -> str:
        """
        Translates a sequence of recognized signs into a grammatically correct natural English sentence.
        
        Args:
            gloss_sequence: List of string sign labels in the order they were performed.
            
        Returns:
            A formatted English sentence string.
        """
        pass
