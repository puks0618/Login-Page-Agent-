
import requests
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from tabulate import tabulate

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import (
    TokenTextSplitter,
    SemanticSplitterNodeParser,
    SentenceWindowNodeParser
)


# === Download Tiny Shakespeare dataset ===
def load_dataset():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    return requests.get(url).text


# === Initialize embedding model ===
def get_embed_model():
    return HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


# === Token-based chunking pipeline ===
def token_chunking_pipeline(text, embed_model):
    splitter = TokenTextSplitter(chunk_size=256, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents([TextNode(text=text)])
    index = VectorStoreIndex(nodes, embed_model=embed_model)
    return index, nodes


# === Semantic-based chunking pipeline ===
def semantic_chunking_pipeline(text, embed_model):
    splitter = SemanticSplitterNodeParser(buffer_size=2, embed_model=embed_model)
    nodes = splitter.get_nodes_from_documents([TextNode(text=text)])
    index = VectorStoreIndex(nodes, embed_model=embed_model)
    return index, nodes


# === Sentence-window chunking pipeline ===
def sentence_window_pipeline(text, embed_model):
    splitter = SentenceWindowNodeParser(window_size=2)
    nodes = splitter.get_nodes_from_documents([TextNode(text=text)])
    index = VectorStoreIndex(nodes, embed_model=embed_model)
    return index, nodes


# === Retrieval and analysis function ===
def retrieve_and_analyze(index, query, embed_model, top_k=3, label=""):
    print(f"\n\n{'=' * 80}")
    print(f"Technique: {label}")
    print(f"Query: {query}")
    query_vec = np.array(embed_model.get_text_embedding(query))
    print(f"Query embedding dim: {query_vec.shape[0]}")
    print("First 8 vals:", np.round(query_vec[:8], 6).tolist())

    retriever = index.as_retriever(similarity_top_k=top_k)
    results = retriever.retrieve(query)

    rows = []
    doc_vectors = []

    for i, node_with_score in enumerate(results):
        node = node_with_score.node
        text = node.text.strip().replace("\n", " ")
        doc_vec = np.array(embed_model.get_text_embedding(text))
        doc_vectors.append(doc_vec)

        cos_sim = cosine_similarity(query_vec.reshape(1, -1), doc_vec.reshape(1, -1))[0][0]
        store_score = node_with_score.score
        chunk_len = len(text)

        rows.append([
            i + 1,
            round(store_score, 6),
            round(cos_sim, 6),
            chunk_len,
            text[:160].strip()
        ])

    # Pretty table
    headers = ["rank", "store_score", "cosine_sim", "chunk_len", "preview"]
    print("\nTop-k results:")
    print(tabulate(rows, headers=headers, tablefmt="github"))

    doc_vectors = np.vstack(doc_vectors)
    print("\nShapes:")
    print(f"  query vector shape: {query_vec.shape}")
    print(f"  stacked doc vectors shape: {doc_vectors.shape}")


# === Main execution ===
def main():
    data = load_dataset()
    embed_model = get_embed_model()
    query = "Who are the two feuding houses?"

    # Token-based
    index_token, _ = token_chunking_pipeline(data, embed_model)
    retrieve_and_analyze(index_token, query, embed_model, top_k=3, label="Token-based")

    # Semantic-based
    index_semantic, _ = semantic_chunking_pipeline(data, embed_model)
    retrieve_and_analyze(index_semantic, query, embed_model, top_k=3, label="Semantic-based")

    # Sentence-window-based
    index_window, _ = sentence_window_pipeline(data, embed_model)
    retrieve_and_analyze(index_window, query, embed_model, top_k=3, label="SentenceWindow")


if __name__ == "__main__":
    main()
