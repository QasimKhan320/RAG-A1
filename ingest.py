
import os
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from astrapy import DataAPIClient


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv()

ASTRA_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")

COLLECTION_NAME = "course_docs"
DATA_FOLDER = Path(__file__).parent / "data"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. Connect to Astra DB
# --------------------------------------------------

def connect_to_astra():

    if not ASTRA_ENDPOINT or not ASTRA_TOKEN:
        raise ValueError("Astra DB credentials are missing from .env")

    client = DataAPIClient()

    database = client.get_database(
        ASTRA_ENDPOINT,
        token=ASTRA_TOKEN
    )

    collection = database.get_collection(COLLECTION_NAME)

    print("Connected to Astra DB successfully!")

    return collection


# --------------------------------------------------
# 3. Split text into chunks
# --------------------------------------------------


def split_into_chunks(text, chunk_size=150, overlap=20):

    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    chunks = []
    current_words = []

    for paragraph in paragraphs:

        words = paragraph.split()

        # Handle paragraphs longer than the chunk size
        if len(words) > chunk_size:

            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []

            start = 0

            while start < len(words):

                chunk = words[start:start + chunk_size]

                chunks.append(" ".join(chunk))

                if start + chunk_size >= len(words):
                    break

                start += chunk_size - overlap

        # Add paragraph if it fits in the current chunk
        elif len(current_words) + len(words) <= chunk_size:

            current_words.extend(words)

        else:

            # Save the previous chunk
            if current_words:
                chunks.append(" ".join(current_words))

            # Preserve overlap when possible without
            # exceeding the approximate chunk size
            if len(words) <= chunk_size - overlap:
                current_words = current_words[-overlap:] + words
            else:
                current_words = words

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks



# --------------------------------------------------
# 4. Load documents
# --------------------------------------------------

def load_documents():

    documents = []

    for file_path in DATA_FOLDER.glob("*.txt"):

        with open(file_path, "r", encoding="utf-8") as file:

            text = file.read().strip()

            if not text:
                print(f"Skipping empty file: {file_path.name}")
                continue

            chunks = split_into_chunks(text)

            for index, chunk in enumerate(chunks):

                documents.append({
                    "text": chunk,
                    "source": file_path.name,
                    "chunk_index": index
                })

        print(f"{file_path.name}: {len(chunks)} chunks")

    if not documents:
        raise ValueError("No text documents found in the data folder.")

    return documents


# --------------------------------------------------
# 5. Main ingestion process
# --------------------------------------------------

def main():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded!")

    collection = connect_to_astra()

    documents = load_documents()

    print("\nGenerating embeddings...")

    texts = [doc["text"] for doc in documents]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Check embedding dimensions
    if embeddings.shape[1] != 384:
        raise ValueError("Expected 384-dimensional embeddings.")

    print("\nPreparing database records...")

    records = []

    for doc, embedding in zip(documents, embeddings):

        # Create a deterministic ID for each chunk
        unique_text = (
            f"{doc['source']}_{doc['chunk_index']}_{doc['text']}"
        )

        document_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        records.append({
            "_id": document_id,
            "text": doc["text"],
            "source": doc["source"],
            "$vector": embedding.tolist()
        })

    # Remove previous records from these source files.
    # This prevents duplicates when ingestion is repeated.
    source_files = list({
        doc["source"] for doc in documents
    })

    for source in source_files:
        collection.delete_many({"source": source})

    # Insert fresh records
    result = collection.insert_many(records)

    print("\nIngestion completed successfully!")

    print(f"Total chunks stored: {len(result.inserted_ids)}")

    print(f"Embedding dimensions: {embeddings.shape[1]}")


# --------------------------------------------------
# 6. Run program
# --------------------------------------------------

if __name__ == "__main__":
    main()
