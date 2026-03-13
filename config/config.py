import os 

try: 
    from dotenv import load_dotenv 
    load_dotenv() 
except Exception:
    pass 

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")  
print("Loaded GROQ_API_KEY:", bool(GROQ_API_KEY))

GROQ_MODEL = "llama3-70b-8192" 

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2" 

CHUNK_SIZE = 500 
CHUNK_OVERLAP = 50 
TOP_K_RESULTS = 3 
DOCS_FOLDER = "docs" 

MAX_SEARCH_RESULTS = 3 
 