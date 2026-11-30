import os
from typing import List

import bm25s
import pandas as pd

from fastllm.paths import data_dir
from fastllm.pipelines.hf_baseline.retrieval.base import BaseRetrieval

# Not in the repository; override with FASTLLM_RETRIEVAL_CORPUS.
CORPUS_PATH = os.environ.get("FASTLLM_RETRIEVAL_CORPUS", str(data_dir() / "retrieved_wiki_geography_history_docs.csv"))

class BM25Retrieval(BaseRetrieval):
    """
    https://huggingface.co/blog/xhluca/bm25s
    """

    def __init__(self, chunk_size: int = 256, chunk_overlap: int = 32, **kwargs):
        df = pd.read_csv(CORPUS_PATH)

        # Split texts into chunks
        chunked_texts = []
        for text in df['text']:
            chunks = self._split_text(str(text), chunk_size, chunk_overlap)
            chunked_texts.extend(chunks)

        self.corpus = chunked_texts

        self.bm25 = bm25s.BM25(corpus=chunked_texts)
        self.bm25.index(bm25s.tokenize(chunked_texts))

    def _split_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Split text into overlapping chunks based on tokens (words)."""
        tokens = text.split()

        if len(tokens) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(tokens):
            end = start + chunk_size
            chunk_tokens = tokens[start:end]
            chunk = ' '.join(chunk_tokens)

            chunks.append(chunk.strip())
            start = end - chunk_overlap

            if start >= len(tokens):
                break

        return [chunk for chunk in chunks if chunk.strip()]

    def retrieve(self, query: List[str], top_k: int = 5) -> pd.DataFrame:
        results = []
        r, s = self.bm25.retrieve(bm25s.tokenize(query), k=top_k)
        for i, (doc, score) in enumerate(zip(r, s)):
            for d, s in zip(doc, score):
                results.append({
                    'query_id': i,
                    'text': d,
                    'score': s
                })
        return pd.DataFrame(results)

if __name__ == "__main__":
    retriever = BM25Retrieval()
    queries = [
        "What is the maximum width of Gangabal Lake in kilometers?",
    ]
    results = retriever.retrieve(queries, top_k=3)
    print(results)
    breakpoint()
