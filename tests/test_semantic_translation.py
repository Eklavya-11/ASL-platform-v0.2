import pytest
from Services.translation_service.semantic_translation import SemanticTranslationService

def test_semantic_translation_exact_match():
    # Setup
    service = SemanticTranslationService()
    
    # Test exact match
    assert service.get_closest_sign("HELLO") == "HELLO"
    
def test_semantic_translation_fallback():
    # If SentenceTransformers is not loaded, it falls back to exact match
    service = SemanticTranslationService()
    
    # "thank you" should match "THANK_YOU" even with exact matching fallback
    assert service.get_closest_sign("thank you") == "THANK_YOU"

def test_sentence_translation():
    service = SemanticTranslationService()
    signs = service.translate_sentence_to_signs("hello please")
    assert signs == ["HELLO", "PLEASE"]
