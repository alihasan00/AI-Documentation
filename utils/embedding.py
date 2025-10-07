from openai import OpenAI
from config.config import OPEN_AI_API_KEY
from config.db import collection
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib


def split_text(text, chunk_size=1000, overlap_size=20):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap_size

    return chunks


def get_open_ai_embeddings(text):
    client = OpenAI(api_key=OPEN_AI_API_KEY)
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    embedding = response.data[0].embedding
    return embedding


def process_chunk_with_embedding(chunk_data):
    index, chunk, url = chunk_data
    try:
        embedding = get_open_ai_embeddings(chunk)
        # Create unique ID by combining URL hash and chunk index
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        unique_id = f"{url_hash}_{index}"

        result = {
            "id": unique_id,
            "text": chunk,
            "embedding": embedding,
            "url": url,
        }
        return result
    except Exception as e:
        print(f"Error processing chunk {index}: {e}")
        return None


def create_embedding(url, text, max_workers=5):
    chunks = split_text(text)
    doc = []

    chunk_data = [(index, chunk, url) for index, chunk in enumerate(chunks)]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(process_chunk_with_embedding, chunk_info): chunk_info[0]
            for chunk_info in chunk_data
        }

        for future in as_completed(future_to_index):
            result = future.result()
            if result is not None:
                doc.append(result)
                print(f"embedding for url is {result['url']} completed")
            else:
                print(f"Failed to process chunk {future_to_index[future]}")

    # Sort by the chunk index (number after the underscore in ID)
    doc.sort(key=lambda x: int(x["id"].split("_")[1]))

    insert_into_chroma(doc)


def insert_into_chroma(doc):
    for item in doc:
        collection.upsert(
            ids=[item.get("id")],
            documents=[item.get("text")],
            embeddings=[item.get("embedding")],
            metadatas=[{"url": item.get("url")}],
        )


def get_embedding(text, n_results=2):
    query_embedding = get_open_ai_embeddings(text)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas"],
    )

    relevant_chunks = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            chunk_data = {
                "chunk_id": results["ids"][0][i],
                "content": doc,
            }
            # Add URL from metadata if available
            if results.get("metadatas") and results["metadatas"][0]:
                metadata = results["metadatas"][0][i]
                if metadata and "url" in metadata:
                    chunk_data["url"] = metadata["url"]
            relevant_chunks.append(chunk_data)

    return relevant_chunks
