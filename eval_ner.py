import json
import httpx
from lib.ner_scorer import compute_micro_f1, score_document

def run():
    """
    Methodology:
    Load data/ner_conll30.json (30 documents, each with document_id, text, gold_entities). 
    For each document, POST /extract with {"text": <doc text>} and read the returned entities. 
    Score using lib/ner_scorer.py. Micro-average across all 30 documents — sum TPs/FPs/FNs 
    across all documents, then compute once.
    """
    with open("data/ner_conll30.json", "r") as f:
        gold_data = json.load(f)
        
    gold_by_doc = {}
    for item in gold_data:
        gold_by_doc[item["document_id"]] = item["gold_entities"]
        
    predictions_by_doc = {}
    detailed_results = []
    
    with httpx.Client(base_url="http://localhost:8000", timeout=60.0) as client:
        for item in gold_data:
            doc_id = item["document_id"]
            text = item["text"]
            
            try:
                response = client.post("/extract", json={"text": text})
                response.raise_for_status()
                pred_entities = response.json().get("entities", [])
            except Exception:
                pred_entities = []
                
            predictions_by_doc[doc_id] = pred_entities
            
            tp, fp, fn = score_document(pred_entities, gold_by_doc[doc_id])
            passed = (fp == 0 and fn == 0)
            
            detailed_results.append({
                "id": doc_id,
                "gold": json.dumps(gold_by_doc[doc_id]),
                "pred": json.dumps(pred_entities),
                "passed": passed
            })
            
    p, r, f1 = compute_micro_f1(predictions_by_doc, gold_by_doc)
    
    return {
        "metric": f1,
        "details": detailed_results,
        "docstring": run.__doc__
    }