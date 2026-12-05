# UOL RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) chatbot built with
Python, Astra DB, Sentence Transformers, Groq, and Flask.

The application embeds text documents, stores their vectors in Astra DB,
retrieves relevant document chunks for each question, and uses a Groq
language model to generate a context-grounded answer.

## Features

- Semantic document search using vector embeddings
- 150-word document chunks with 20-word overlap
- Cosine-similarity retrieval from Astra DB
- Relevance filtering for retrieved chunks
- Groq-powered answer generation
- Source filename attribution
- Flask JSON API
- Responsive browser chatbot interface
- Safe text rendering on the frontend

## Technology Stack

- Python 3.11
- Flask
- Astra DB Serverless
- AstraPy
- Sentence Transformers
- `sentence-transformers/all-MiniLM-L6-v2`
- Groq API
- `openai/gpt-oss-120b`
- python-dotenv

## Project Structure

```text
RAG/
├── app.py              # Flask web application and /ask API endpoint
├── rag.py              # Retrieval and Groq answer-generation pipeline
├── ingest.py           # Document chunking and Astra DB ingestion
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── data/
│   ├── ai_course.txt
│   ├── library.txt
│   └── university.txt
└── templates/
    └── index.html      # Chatbot web interface
```

## How It Works

1. Text files are loaded from the `data/` folder.
2. Each document is split into overlapping chunks.
3. Every chunk is converted into a 384-dimensional embedding.
4. Chunk text, source filename, and vectors are stored in Astra DB.
5. A user question is converted into an embedding.
6. Astra DB returns the three most relevant chunks.
7. Chunks with similarity below `0.40` are ignored.
8. Remaining chunks are supplied to Groq as context.
9. The model generates an answer using only the supplied context.
10. The web interface displays the answer and source filenames.

## Prerequisites

You need:

- Python 3.11
- An Astra DB database
- An Astra DB application token
- A Groq API key

## Astra DB Setup

Create a vector-enabled collection named `course_docs` with:

- Vector dimensions: `384`
- Similarity metric: Cosine

The collection stores the following fields:

```text
_id
text
source
$vector
```

## Configuration

Copy `.env.example` to `.env`:

```bash
copy .env.example .env
```

Add your credentials:

```dotenv
ASTRA_DB_API_ENDPOINT=https://your-database-id.apps.astra.datastax.com
ASTRA_DB_APPLICATION_TOKEN=your_astra_application_token
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private. It is excluded by `.gitignore`.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Ingest Documents

Place `.txt` documents inside `data/`, then run:

```bash
python ingest.py
```

The ingestion script:

- Reads every `.txt` file in `data/`
- Generates a 384-dimensional embedding for each chunk
- Creates deterministic chunk IDs
- Removes previous records for each ingested source
- Inserts fresh records into the `course_docs` collection

## Run the Application

Start the Flask server:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Run Retrieval from the Terminal

The RAG pipeline can also be tested without the web interface:

```bash
python rag.py
```

## API Endpoint

### `POST /ask`

Request:

```json
{
  "question": "How many books can a student borrow?"
}
```

Successful response:

```json
{
  "answer": "A student can borrow up to three books.",
  "sources": [
    "library.txt"
  ]
}
```

If no sufficiently relevant chunks are found:

```json
{
  "answer": "I couldn't find relevant information in the provided documents.",
  "sources": []
}
```

## Retrieval Configuration

- Chunk size: `150 words`
- Chunk overlap: `20 words`
- Embedding dimensions: `384`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval count: Top `3`
- Minimum similarity: `0.40`
- Generation model: `openai/gpt-oss-120b`

## Testing Suggestions

Create an evaluation set containing:

- Questions with exact answers in the documents
- Paraphrased questions
- Ambiguous questions
- Unrelated questions
- Multi-source questions

Useful metrics include:

- Retrieval accuracy
- Precision@3
- Recall
- Mean Reciprocal Rank
- Out-of-domain rejection rate
- Hallucination rate
- Source attribution accuracy

## Security Notes

- Never commit real credentials or `.env`.
- Do not enable Flask debug mode in production.
- Add rate limiting before exposing `/ask` publicly.
- Set generation limits and request timeouts for the Groq API.
