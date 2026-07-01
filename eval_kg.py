import json
import httpx
from lib.cypher_normalizer import normalize_cypher

def run():
    """
    Methodology:
    Load data/kg_questions.json (25 NL→Cypher pairs, each with question, gold_cypher). 
    For each question, POST /kg/query with {"question": q}. Normalize both via lib/cypher_normalizer.py. 
    Score 1 if normalized-equal, 0 otherwise. 422 UnsupportedQueryError is excluded from the denominator. 
    5xx scores 0 and counts as an answered failure.
    """
    with open("data/kg_questions.json", "r") as f:
        fixtures = json.load(f)
        
    supported_count = 0
    correct_count = 0
    detailed_results = []
    
    with httpx.Client(base_url="http://localhost:8000", timeout=60.0) as client:
        for idx, item in enumerate(fixtures):
            q = item["question"]
            gold_cypher = item["gold_cypher"]
            
            try:
                response = client.post("/kg/query", json={"question": q})
                
                if response.status_code == 422:
                    continue
                    
                supported_count += 1
                
                if response.status_code >= 500:
                    passed = False
                    pred_cypher = "SERVER_ERROR_5XX"
                else:
                    response.raise_for_status()
                    pred_cypher = response.json().get("cypher", "")
                    passed = (normalize_cypher(pred_cypher) == normalize_cypher(gold_cypher))
                    
                if passed:
                    correct_count += 1
                    
                detailed_results.append({
                    "id": f"KG_{idx}",
                    "gold": gold_cypher,
                    "pred": pred_cypher,
                    "passed": passed
                })
            except Exception:
                supported_count += 1
                detailed_results.append({
                    "id": f"KG_{idx}",
                    "gold": gold_cypher,
                    "pred": "CLIENT_EXCEPTION_FAILED",
                    "passed": False
                })
                
    em_accuracy = (correct_count / supported_count) if supported_count > 0 else 0.0
    
    return {
        "metric": em_accuracy,
        "details": detailed_results,
        "docstring": run.__doc__
    }