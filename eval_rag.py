import json
import httpx
from lib.grounding_scorer import score_grounding

def run():
    """
    Methodology:
    Load data/rag_questions.json (20 RAG questions). For each question, POST /rag/answer with k. 
    If the response answer is the canonical decline string "I cannot answer this from the available sources.", 
    exclude from the denominator. Otherwise, read candidate set from retrieved and score as grounded 
    iff citations >= 1 and every cited chunk_id is in the candidate set.
    """
    with open("data/rag_questions.json", "r") as f:
        fixtures = json.load(f)
        
    answered_count = 0
    grounded_count = 0
    detailed_results = []
    
    canonical_decline = "I cannot answer this from the available sources."
    
    with httpx.Client(base_url="http://localhost:8000", timeout=60.0) as client:
        for idx, item in enumerate(fixtures):
            q = item["question"]
            k = item.get("k", 5)
            
            try:
                response = client.post("/rag/answer", json={"question": q, "k": k})
                response.raise_for_status()
                res_json = response.json()
                
                answer_text = res_json.get("answer", "")
                
                if answer_text.strip() == canonical_decline:
                    continue
                    
                answered_count += 1
                is_grounded = score_grounding(res_json)
                
                if is_grounded:
                    grounded_count += 1
                    
                detailed_results.append({
                    "id": item.get("question_id", f"RAG_{idx}"),
                    "gold": "Grounded Response Expected",
                    "pred": f"Answer: {answer_text} | Citations: {res_json.get('citations')}",
                    "passed": is_grounded
                })
            except Exception:
                answered_count += 1
                detailed_results.append({
                    "id": item.get("question_id", f"RAG_{idx}"),
                    "gold": "Grounded Response Expected",
                    "pred": "ERROR_FAILED_REQUEST",
                    "passed": False
                })
                
    grounding_rate = (grounded_count / answered_count) if answered_count > 0 else 0.0
    
    return {
        "metric": grounding_rate,
        "details": detailed_results,
        "docstring": run.__doc__
    }