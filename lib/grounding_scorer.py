def score_grounding(answer_data: dict) -> bool:
    """
    Scores grounding as True iff the response's citations array has length >= 1
    AND every cited chunk_id is in the candidate (retrieved) set.
    """
    citations = answer_data.get("citations", [])
    retrieved = answer_data.get("retrieved", [])
    
    if len(citations) < 1:
        return False
        
    retrieved_ids = {chunk.get("chunk_id") for chunk in retrieved if "chunk_id" in chunk}
    
    for cited_id in citations:
        if cited_id not in retrieved_ids:
            return False
            
    return True