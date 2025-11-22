from .embedding_retrieval import FAISSRetrieval
from .bm25_retrieval import BM25Retrieval

def get_retriever(retriever_type: str, **kwargs):
    if retriever_type == "faiss":
        embedding_model_name='models/embeddinggemma-300m'
        return FAISSRetrieval(embedding_model_name=embedding_model_name, **kwargs)
    elif retriever_type == "bm25":
        return BM25Retrieval(**kwargs)
    else:
        raise ValueError(f"Unknown retriever type: {retriever_type}")