import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sentence_transformers import SentenceTransformer
from config.config import EMBEDDING_MODEL_NAME


def get_embedding_model():
    """
    Load and return the sentence-transformers embedding model.
    Runs entirely on CPU — no GPU needed.
    Model downloads once (~90MB) and caches automatically.
    """
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model: {str(e)}")


def embed_texts(model, texts: list):
    """
    Convert a list of text strings into float vectors.
    Used for indexing document chunks and embedding user queries.
    """
    try:
        if not texts:
            raise ValueError("texts list is empty — nothing to embed.")
        return model.encode(texts, convert_to_numpy=True)
    except Exception as e:
        raise RuntimeError(f"Failed to embed texts: {str(e)}")