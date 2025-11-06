import json
from typing import *
import faiss
from faiss import write_index, read_index
import os
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import blingfire as bf
from collections.abc import Iterable
# blingfire-0.1.8
import numpy as np
from inferencePipeline.retrieval.base import BaseRetrieval

WIKI_PATH = "/home/mpham/workspace/source/fast-llm/data/wikidump/wikipedia202307"
ID_PATH = "/home/mpham/workspace/source/fast-llm/data/wikidump/wikipedia202307/wiki_2023_index.parquet"
INDEX_PATH = "/home/mpham/workspace/source/fast-llm/data/wikidump/wikipedia_202307.index"
SAVED_INDEX_PATH = "/home/mpham/workspace/source/fast-llm/data/wikidump/wikipedia_202307_gemma3.index"
CORPUS_PATH = "data/retrieved_wiki_geography_history_docs.csv"


def process_documents(documents: Iterable[str],
                      document_ids: Iterable,
                      split_sentences: bool = True,
                      filter_len: int = 3,
                      disable_progress_bar: bool = False) -> pd.DataFrame:
    """
    Main helper function to process documents from the EMR.

    :param documents: Iterable containing documents which are strings
    :param document_ids: Iterable containing document unique identifiers
    :param document_type: String denoting the document type to be processed
    :param document_sections: List of sections for a given document type to process
    :param split_sentences: Flag to determine whether to further split sections into sentences
    :param filter_len: Minimum character length of a sentence (otherwise filter out)
    :param disable_progress_bar: Flag to disable tqdm progress bar
    :return: Pandas DataFrame containing the columns `document_id`, `text`, `section`, `offset`
    """
    
    df = sectionize_documents(documents, document_ids, disable_progress_bar)

    if split_sentences:
        df = sentencize(df.text.values, 
                        df.document_id.values,
                        df.offset.values, 
                        filter_len, 
                        disable_progress_bar)
    return df


def sectionize_documents(documents: Iterable[str],
                         document_ids: Iterable,
                         disable_progress_bar: bool = False) -> pd.DataFrame:
    """
    Obtains the sections of the imaging reports and returns only the 
    selected sections (defaults to FINDINGS, IMPRESSION, and ADDENDUM).

    :param documents: Iterable containing documents which are strings
    :param document_ids: Iterable containing document unique identifiers
    :param disable_progress_bar: Flag to disable tqdm progress bar
    :return: Pandas DataFrame containing the columns `document_id`, `text`, `offset`
    """
    processed_documents = []
    for document_id, document in tqdm(zip(document_ids, documents), total=len(documents), disable=disable_progress_bar):
        row = {}
        text, start, end = (document, 0, len(document))
        row['document_id'] = document_id
        row['text'] = text
        row['offset'] = (start, end)

        processed_documents.append(row)

    _df = pd.DataFrame(processed_documents)
    if _df.shape[0] > 0:
        return _df.sort_values(['document_id', 'offset']).reset_index(drop=True)
    else:
        return _df


def sentencize(documents: Iterable[str],
               document_ids: Iterable,
               offsets: Iterable[tuple[int, int]],
               filter_len: int = 3,
               disable_progress_bar: bool = False) -> pd.DataFrame:
    """
    Split a document into sentences. Can be used with `sectionize_documents`
    to further split documents into more manageable pieces. Takes in offsets
    to ensure that after splitting, the sentences can be matched to the
    location in the original documents.

    :param documents: Iterable containing documents which are strings
    :param document_ids: Iterable containing document unique identifiers
    :param offsets: Iterable tuple of the start and end indices
    :param filter_len: Minimum character length of a sentence (otherwise filter out)
    :return: Pandas DataFrame containing the columns `document_id`, `text`, `section`, `offset`
    """

    document_sentences = []
    for document, document_id, offset in tqdm(zip(documents, document_ids, offsets), total=len(documents), disable=disable_progress_bar):
        try:
            _, sentence_offsets = bf.text_to_sentences_and_offsets(document)
            for o in sentence_offsets:
                if o[1]-o[0] > filter_len:
                    sentence = document[o[0]:o[1]]
                    abs_offsets = (o[0]+offset[0], o[1]+offset[0])
                    row = {}
                    row['document_id'] = document_id
                    row['text'] = sentence
                    row['offset'] = abs_offsets
                    document_sentences.append(row)
        except:
            continue
    return pd.DataFrame(document_sentences)


class FAISSParquetRetrieval(BaseRetrieval):
    def __init__(self, index_path: str = INDEX_PATH, embedding_model_name: str = "models/embeddinggemma-300m", device: str = 'cpu', **kwargs):
        super().__init__()
        self.index = faiss.read_index(index_path)
        self.embedding_model = SentenceTransformer(embedding_model_name, device=device)
        self.doc = pd.read_parquet(ID_PATH, columns=['id', 'file'])
        
        # Cache for loaded files
        self.file_cache = {}


    def _load_file_data(self, file_name):
        """Load parquet file data with caching."""
        if file_name not in self.file_cache:
            try:
                _df = pd.read_parquet(f"{WIKI_PATH}/{file_name}", columns=['id', 'text'])
                # Convert to dict for faster lookup
                self.file_cache[file_name] = _df.set_index('id')['text'].to_dict()
            except Exception as e:
                print(f"Error loading {file_name}: {e}")
                self.file_cache[file_name] = {}
        return self.file_cache[file_name]

    def retrieve(self, query: List[str], top_k: int = 5) -> pd.DataFrame:
        """
        Retrieve relevant documents from the FAISS index based on the input query.
        """
        # Handle single query as list
        if isinstance(query, str):
            query = [query]
        
        query_embedding = self.embedding_model.encode([str(q) for q in query], normalize_embeddings=True)
        search_score, search_index = self.index.search(np.array(query_embedding).astype('float32'), top_k)
        
        ## Get the article and associated file location using the index
        wikipedia_file_data = []
        for query_idx, (scores, indices) in enumerate(zip(search_score, search_index)):
            for rank, (scr, idx) in enumerate(zip(scores, indices)):
                scr_idx = idx
                _df = self.doc.loc[scr_idx].copy()
                _df['query_id'] = query_idx  # Track which query this belongs to
                _df['score'] = scr          # Include similarity score
                wikipedia_file_data.append(_df)
        
        wikipedia_file_data = pd.DataFrame(wikipedia_file_data).reset_index(drop=True) #pd.concat(wikipedia_file_data).reset_index(drop=True)
        wikipedia_file_data = wikipedia_file_data[['id', 'query_id', 'score', 'file']].drop_duplicates().sort_values(['query_id', 'file', 'id']).reset_index(drop=True)

        ## Get text data from cache or load files
        wiki_text_data = []
        for file in wikipedia_file_data.file.unique():
            file_data = self._load_file_data(file)
            file_docs = wikipedia_file_data[wikipedia_file_data['file'] == file]
            
            for _, row in file_docs.iterrows():
                doc_id = row['id']
                if doc_id in file_data:
                    wiki_text_data.append({
                        'id': doc_id,
                        'text': file_data[doc_id],
                        'query_id': row['query_id'],
                        'score': row['score']
                    })
        
        wiki_text_data = pd.DataFrame(wiki_text_data)

        # results = {}
        # ## Parse documents into sentences
        # if len(wiki_text_data) > 0:
        #     for query_id in wiki_text_data['query_id'].unique():
        #         subset = wiki_text_data[wiki_text_data['query_id'] == query_id]
        #         processed_wiki_text_data = process_documents(
        #             subset.text.values,
        #             subset.id.values,
        #             split_sentences=False,
        #             disable_progress_bar=True
        #         )
        #         results[query_id] = processed_wiki_text_data
            
        return wiki_text_data

DOC_JSON="data/wikidump/wikipedia_202307_gemma3.index.id2text.json"

class FAISSRetrieval(BaseRetrieval):
    def __init__(self, doc_json=DOC_JSON, index_path=SAVED_INDEX_PATH, embedding_model_name: str = "models/embeddinggemma-300m", device: str = 'cpu', **kwargs):
        super().__init__()
        self.index = faiss.read_index(index_path)
        self.embedding_model = SentenceTransformer(embedding_model_name, device=device)
        self.doc = json.load(open(doc_json, 'r'))
        
    def retrieve(self, query: List[str], top_k: int = 5) -> pd.DataFrame:

        query_embedding = self.embedding_model.encode([str(q) for q in query], normalize_embeddings=True)
        search_score, search_index = self.index.search(np.array(query_embedding).astype('float32'), top_k)
        search_results = []
        for i, (scores, indices) in enumerate(zip(search_score, search_index)):
            for score, idx in zip(scores, indices):
                search_results.append({
                    'query': query[i],
                    'doc_id': idx,
                    'text': self.doc[str(idx)],
                    'score': score
                })
        return pd.DataFrame(search_results)


class FAISSIndexer:
    def __init__(self, embedding_model_name: str = "models/embeddinggemma-300m", device: str = 'cpu', chunk_size:int=512, chunk_overlap:int=50, **kwargs):
        super().__init__()
        self.embedding_model = SentenceTransformer(embedding_model_name, device=device)
        
        if embedding_model_name == "models/embeddinggemma-300m":
            self.dimension = 768
        else:
            self.dimension = 768  # Default dimension, adjust as needed
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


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
    
    def build_index(self, documents: List[str], saved_index_path: str = SAVED_INDEX_PATH):
        """
        Build a FAISS index from the provided documents and save it to disk.
        """
        # Generate embeddings
        # Create FAISS index
        index = faiss.IndexFlatIP(self.dimension)  # Using Inner Product (dot product) for similarity
        mapping = faiss.IndexIDMap(index)

        # Split texts into chunks
        chunked_texts = []
        for text in documents:
            chunks = self._split_text(str(text), self.chunk_size, self.chunk_overlap)
            chunked_texts.extend(chunks)

        # chunked_texts = chunked_texts[:2048]
        for i in tqdm(range(0, len(chunked_texts), 1024)):
            batch_texts = chunked_texts[i:i+1024]
            embeddings = self.embedding_model.encode([str(doc) for doc in batch_texts], normalize_embeddings=True)
            mapping.add_with_ids(np.array(embeddings).astype('float32'), np.arange(i, i + len(batch_texts)))

        # Optionally save a copy
        faiss.write_index(mapping, saved_index_path)

        # Save the mappping id to text
        id_to_text = {i: chunked_texts[i] for i in range(len(chunked_texts))}
        import json
        with open(f"{saved_index_path}.id2text.json", 'w') as f:
            json.dump(id_to_text, f, indent=4)

if __name__ == "__main__":
    # indexer = FAISSIndexer(
    #     embedding_model_name="models/embeddinggemma-300m", 
    #     device='cuda',
    #     chunk_size=256,
    #     chunk_overlap=32,
    # )

    # df = pd.read_csv(CORPUS_PATH)
    # documents = df['text'].tolist()
    # indexer.build_index(documents, saved_index_path=SAVED_INDEX_PATH)

    retriever = FAISSRetrieval(
        doc_json=f"{SAVED_INDEX_PATH}.id2text.json",
        index_path=SAVED_INDEX_PATH,
        embedding_model_name="models/embeddinggemma-300m", 
        device='cuda'
    )

    queries = [
        "What is the highest mountain in the world?",
    ]
    results = retriever.retrieve(queries, top_k=3)
    print(results)
    print(results.text.values)
    breakpoint()
