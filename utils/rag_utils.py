import os 
import sys 
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) 

import faiss 
import numpy as np 
from models.embeddings import get_embedding_model, embed_texts 
from config.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS, DOCS_FOLDER 

def load_documents() -> list:
    texts = []
    try:
        if not os.path.exists(DOCS_FOLDER):
            print(f"[RAG] Warning: docs folder '{DOCS_FOLDER}' not found.")
            return texts 
        
        for filename in os.listdir(DOCS_FOLDER):
            if filename.endswith(".txt"):
                filepath = os.path.join(DOCS_FOLDER, filename) 
                with open(filepath, "r", encoding= "utf-8") as f:
                    content = f.read().strip() 
                    if content:
                        texts.append(content) 
                        print(f"[RAG] Loaded: {filename}") 

        print(f"[RAG] Total documents loaded: {len(texts)}") 
    except Exception as e:
        print(f"[RAG] Error loading documents: {str(e)}") 
    return texts 

def chunk_text(text: str) -> list:
    try:
        chunks = [] 
        start = 0
        while start < len(text):
            chunk = text[start: start + CHUNK_SIZE] 
            if chunk.strip():
                chunks.append(chunk) 
            start+= CHUNK_SIZE - CHUNK_OVERLAP
        return chunks 
    except Exception as e:
        print(f"[RAG] Error chunking text: {str(e)}") 
        return []  
    

def build_vector_store():
    try:
        embedding_model = get_embedding_model() 
        all_chunks = [] 

        for text in load_documents():
            all_chunks.extend(chunk_text(text)) 

        if not all_chunks:
            print("[RAG] No chunks found. Add .txt files to docs/ folder.") 
            return None, [] 
        
        print(f"[RAG] Embedding {len(all_chunks)} chunks...") 
        vectors = embed_texts(embedding_model, all_chunks).astype(np.float32) 

        index = faiss.IndexFlatL2(vectors.shape[1]) 
        index.add(vectors) 

        print(f"[RAG] Vector store ready: {len(all_chunks)} chunks indexed.") 
        return index, all_chunks 
    
    except Exception as e:
        print(f"[RAG] Error building vector store: {str(e)}") 
        return None, [] 
    
def retrieve_chunks(query: str, index, all_chunks: list) -> list:
    try:
        if index is None or not all_chunks:
            return [] 
        
        embedding_model =  get_embedding_model() 
        query_vec = embed_texts(embedding_model, [query]).astype(np.float32) 
        _, indices = index.search(query_vec, TOP_K_RESULTS) 

        results = [
            all_chunks[i]
            for i in indices[0] 
            if i < len(all_chunks)
        ] 
        print(f"[RAG] Retrieved {len(results)} chunks for query.") 
        return results  
    except Exception as e:
        print (f"[RAG] Error retrieving chunks: {str(e)}") 
        return [] 
