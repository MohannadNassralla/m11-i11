import re

def normalize_cypher(query: str) -> str:
    """
    Collapses runs of whitespace, uppercases specific Cypher keywords,
    and strips trailing semicolons.
    """
    if not query:
        return ""
    
    query = query.strip().rstrip(';')
    query = re.sub(r'\s+', ' ', query)
    
    keywords = ["MATCH", "RETURN", "WHERE", "OPTIONAL", "WITH", "LIMIT", "ORDER BY"]
    
    for kw in keywords:
        pattern = re.compile(r'\b' + re.escape(kw) + r'\b', re.IGNORECASE)
        query = pattern.sub(kw, query)
        
    return query.strip()