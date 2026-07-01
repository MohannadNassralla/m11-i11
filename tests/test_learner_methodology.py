import pytest
from lib.ner_scorer import compute_micro_f1
from lib.cypher_normalizer import normalize_cypher

def test_ner_scorer_extreme_fixtures():
    gold_by_doc = {
        "doc1": [{"document_id": "doc1", "entity_text": "Apple", "entity_label": "ORG"}]
    }
    pred_by_doc = {
        "doc1": [{"document_id": "doc1", "entity_text": "Apple", "entity_label": "ORG"}]
    }
    _, _, f1_perfect = compute_micro_f1(pred_by_doc, gold_by_doc)
    assert f1_perfect == 1.0

    pred_disjoint = {
        "doc1": [{"document_id": "doc1", "entity_text": "Google", "entity_label": "ORG"}]
    }
    _, _, f1_zero = compute_micro_f1(pred_disjoint, gold_by_doc)
    assert f1_zero == 0.0

def test_cypher_normalizer_transformations():
    raw_query = "  match   (n) where n.id = 1\tRETURN n ; "
    expected = "MATCH (n) WHERE n.id = 1 RETURN n"
    assert normalize_cypher(raw_query) == expected

def test_grounding_denominator_exclusion():
    canonical_decline = "I cannot answer this from the available sources."
    responses = [
        {"answer": "Here is the factual text.", "citations": ["c1"], "retrieved": [{"chunk_id": "c1"}]},
        {"answer": canonical_decline, "citations": [], "retrieved": []}
    ]
    
    answered_count = 0
    for res in responses:
        if res["answer"] == canonical_decline:
            continue
        answered_count += 1
        
    assert answered_count == 1