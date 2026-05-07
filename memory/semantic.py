import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer('all-MiniLM-L6-v2')

from dotenv import load_dotenv
load_dotenv()

client = QdrantClient(
    host=os.getenv("QDRANT_HOST", "localhost"),
    port=int(os.getenv("QDRANT_PORT", 6333))
)

try:
    client.create_collection(
        collection_name="items",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )
except Exception:
    pass


def store(text: str) -> None:
    vector = embedder.encode(text).tolist()  # fixed: was .tolist (missing parentheses)
    point = PointStruct(
        id=str(uuid.uuid4()),
        vector=vector,
        payload={"text": text}
    )
    client.upsert(collection_name="items", points=[point])


def search(query: str) -> float:
    vector = embedder.encode(query).tolist()
    results = client.search(collection_name="items", query_vector=vector, limit=1)
    if not results:
        return 0.0
    return results[0].score


def return_text(query: str) -> str:
    vector = embedder.encode(query).tolist()
    results = client.search(collection_name="items", query_vector=vector, limit=1)
    if not results:
        return "No relevant documents found."
    return results[0].payload["text"]
