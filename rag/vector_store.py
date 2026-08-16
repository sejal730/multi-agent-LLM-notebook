import os
import chromadb
from google import genai


# =========================================================
# Gemini Client
# =========================================================

API_KEY = os.getenv("GEMINI_API_KEY")

client_gemini = genai.Client(
    api_key=API_KEY
)


# =========================================================
# ChromaDB
# =========================================================

chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="nexusai_documents",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)


# =========================================================
# Gemini Embedding
# =========================================================

def create_embeddings(texts):

    response = client_gemini.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )

    return [
        item.values
        for item in response.embeddings
    ]


# =========================================================
# Store Chunks
# =========================================================

def store_chunks(chunks):

    if not chunks:
        return

    embeddings = create_embeddings(chunks)

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )


# =========================================================
# Search Chunks
# =========================================================

def search_chunks(query, n_results=3):

    query_embedding = create_embeddings(
        [query]
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return results["documents"][0]