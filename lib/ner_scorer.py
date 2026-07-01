def score_document(pred: list, gold: list) -> tuple:
    """
    Computes True Positives, False Positives, and False Negatives for a single document.
    Matching is based on the tuple: (document_id, entity_text, entity_label).
    """
    tp, fp, fn = 0, 0, 0
    
    gold_set = {(e['document_id'], e['entity_text'], e['entity_label']) for e in gold}
    pred_set = {(e['document_id'], e['entity_text'], e['entity_label']) for e in pred}
    
    for p in pred_set:
        if p in gold_set:
            tp += 1
        else:
            fp += 1
            
    for g in gold_set:
        if g not in pred_set:
            fn += 1
            
    return tp, fp, fn

def compute_micro_f1(predictions_by_doc: dict, gold_by_doc: dict) -> tuple:
    """
    Computes micro-averaged Precision, Recall, and F1 score across all documents.
    """
    total_tp, total_fp, total_fn = 0, 0, 0
    
    for doc_id in gold_by_doc:
        preds = predictions_by_doc.get(doc_id, [])
        golds = gold_by_doc[doc_id]
        tp, fp, fn = score_document(preds, golds)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1