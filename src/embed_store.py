import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/processed/chunks.json"
INDEX_PATH = "vector_store/faiss_index.bin"
METADATA_PATH = "vector_store/metadata.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks():
    # reading back the chunks I generated in ingest.py
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_index():
    chunks = load_chunks()
    texts = [chunk["text"] for chunk in chunks]

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # this is the slow part - converting every employee record into a vector
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    # using a flat L2 index - straightforward distance-based similarity search
    # this dataset is small enough (10k records) that I don't need approximate indexing
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    # FAISS only stores the vectors themselves, not the original text
    # so I'm saving the chunks separately - position i in the index lines up with metadata[i]
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"FAISS index built with {index.ntotal} vectors, dimension {dimension}")
    print(f"Index saved to {INDEX_PATH}")
    print(f"Metadata saved to {METADATA_PATH}")


if __name__ == "__main__":
    build_index()