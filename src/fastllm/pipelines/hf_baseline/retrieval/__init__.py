def get_retriever(retriever_type: str, **kwargs):
    """``retriever_type``: "bm25" (lexical) or "faiss" (embedding index). Needs fastllm[rag]."""
    if retriever_type == "faiss":
        from .embedding_retrieval import EMBEDDING_MODEL, FAISSRetrieval

        return FAISSRetrieval(embedding_model_name=EMBEDDING_MODEL, **kwargs)
    if retriever_type == "bm25":
        from .bm25_retrieval import BM25Retrieval

        return BM25Retrieval(**kwargs)
    raise ValueError(f"Unknown retriever type: {retriever_type}")
