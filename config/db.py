import chromadb
from chromadb.errors import NotFoundError

chroma_client = chromadb.PersistentClient(path="./chroma_db")

try:
    collection = chroma_client.get_collection(name="fastapi")
    print("✅ Found existing FastAPI collection")
except NotFoundError:
    print("🆕 Created new FastAPI collection")
    collection = chroma_client.create_collection(name="fastapi")
