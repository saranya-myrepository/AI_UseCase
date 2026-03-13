import sys 
import os 
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) 

from duckduckgo_search import DDGS 
from config.config import MAX_SEARCH_RESULTS 

def web_search(query: str):
    try:
        results = [] 
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results= MAX_SEARCH_RESULTS):
                title = r.get("title", "") 
                body = r.get("body", "") 
                results.append(f"**{title}**: {body}") 

            if results:
                print(f"[WEB] Found {len(results)} results for: {query}") 
                return "\n\n".join(results) 
            
            return "No web results found for this query." 
        
    except Exception as e:
        print(f"[WEB] Search error: {str(e)}") 
        return (
            "Live web search is temporarily unavailable." 
            "Please try again shortly, or use document mode."
        )