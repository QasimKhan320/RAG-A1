
import os
from dotenv import load_dotenv
from astrapy import DataAPIClient
from sentence_transformers import SentenceTransformer
from groq import Groq

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

ASTRA_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not ASTRA_ENDPOINT or not ASTRA_TOKEN or not GROQ_API_KEY:
    raise ValueError("Missing API credentials in .env file")


# --------------------------------------------------
# 2. Connect to Astra DB
# --------------------------------------------------

client = DataAPIClient()

database = client.get_database(
    ASTRA_ENDPOINT,
    token=ASTRA_TOKEN
)

collection = database.get_collection("course_docs")


# --------------------------------------------------
# 3. Load embedding model and Groq client
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(MODEL_NAME)

groq_client = Groq(api_key=GROQ_API_KEY)

GROQ_MODEL = "openai/gpt-oss-120b"

# Similarity threshold from our Assignment 03 setup
SIMILARITY_THRESHOLD = 0.40


# --------------------------------------------------
# 4. Retrieve relevant chunks from Astra DB
# --------------------------------------------------

def retrieve_chunks(question):

    # Convert question into a 384-dimensional vector
    question_vector = embedding_model.encode(question).tolist()

    # Search Astra DB for the 3 most relevant chunks
    results = collection.find(
        {},
        sort={"$vector": question_vector},
        limit=3,
        include_similarity=True
    )

    relevant_chunks = []

    for doc in results:

        similarity = float(doc.get("$similarity", 0))

        # Ignore chunks below our relevance threshold
        if similarity < SIMILARITY_THRESHOLD:
            continue

        relevant_chunks.append({
            "text": doc.get("text", ""),
            "source": doc.get("source", "unknown")
        })

    return relevant_chunks


# --------------------------------------------------
# 5. Generate an answer using Groq
# --------------------------------------------------

def generate_answer(question, context):

    system_prompt = """
    You are a university document assistant.

    Answer the user's question using ONLY the information
    provided in the context.

    Follow these rules:

    1. Do not use outside knowledge.
    2. Do not invent facts or information.
    3. If the answer is not available in the context,
       clearly say that the information is not available
       in the provided documents.
    4. Give clear and concise answers.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {question}
    """

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    return answer or "No answer was generated."


# --------------------------------------------------
# 6. Main function: Retrieval + Generation
# --------------------------------------------------

def answer_question(question):

    # First retrieve relevant information
    chunks = retrieve_chunks(question)

    # If no relevant information was found
    if not chunks:
        return {
            "answer": "I couldn't find relevant information in the provided documents.",
            "sources": []
        }

    # Combine retrieved chunks into one context
    context_parts = []

    for chunk in chunks:
        context_parts.append(
            f"Source: {chunk['source']}\n"
            f"Content: {chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Generate the final answer using Groq
    answer = generate_answer(question, context)

    # Extract unique source filenames
    sources = list(dict.fromkeys(
        chunk["source"] for chunk in chunks
    ))

    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------------------------
# 7. Test rag.py independently
# --------------------------------------------------

if __name__ == "__main__":

    question = input("Enter your question: ")

    if not question.strip():
        print("Please enter a question.")
    else:
        result = answer_question(question)

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")
        for source in result["sources"]:
            print("-", source)
