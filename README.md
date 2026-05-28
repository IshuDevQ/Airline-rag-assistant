# Airline Enterprise RAG Assistant using Local Llama

A local Retrieval-Augmented Generation application for answering questions from airline policy and operations documents.

This project demonstrates an enterprise-style Generative AI workflow using local Llama models, document ingestion, semantic search, vector indexing, grounded response generation, hallucination-aware prompting, and source-aware retrieval.

Unlike cloud-based RAG systems, this implementation runs locally using Ollama. This makes it useful for privacy-aware enterprise AI prototyping where documents should not be sent to external LLM APIs.

---

## Features

- Local Llama model through Ollama
- Local embedding generation using Ollama
- PDF document ingestion
- Sample airline policy demo
- Text extraction and document chunking
- FAISS vector database
- Semantic similarity search
- Retrieval-Augmented Generation
- Source-aware question answering
- Hallucination-reduction prompt
- Prompt-injection awareness
- Retrieved source context display
- Streamlit user interface

---

## Screenshots

### Application Interface

![Application Interface](screenshots/homepage.png)

### Vector Index Creation

![Vector Index Creation](screenshots/index_created.png)

### Grounded Answer from Retrieved Context

![Grounded Answer](screenshots/grounded_answer.png)

### Unsupported Question Handling

![Unsupported Question Handling](screenshots/unsupported_question.png)

### Retrieved Source Context

![Retrieved Source Context](screenshots/source_context.png)

---

## Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- Llama
- FAISS
- PyPDF
- Nomic Embed Text

---

## Architecture

```text
PDF / Policy Document
        ↓
Text Extraction
        ↓
Document Chunking
        ↓
Local Embedding Generation with Ollama
        ↓
FAISS Vector Store
        ↓
Similarity Search
        ↓
Retrieved Context
        ↓
Llama through Ollama
        ↓
Grounded Answer + Retrieved Sources
```

---

## Project Structure

```text
AirlineRAG/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── evaluation_questions.md
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   └── prompts.py
│
├── data/
│   └── sample_airline_policy.txt
│
├── screenshots/
│   ├── homepage.png
│   ├── index_created.png
│   ├── grounded_answer.png
│   ├── unsupported_question.png
│   └── source_context.png
│
└── vectorstore/
```

---

## How It Works

The application follows a standard RAG pipeline.

First, an airline policy or operations document is loaded. The app supports both uploaded PDF files and a sample airline policy text file.

The document is then split into smaller overlapping chunks. Each chunk is converted into an embedding using a local Ollama embedding model. These embeddings are stored in a FAISS vector database.

When a user asks a question, the app searches the FAISS vector store for the most relevant chunks. These chunks are passed as context to a local Llama model through Ollama.

The model is instructed to answer only from the retrieved context. If the uploaded documents do not contain enough information, the assistant is expected to respond with:

```text
I do not have enough information in the uploaded documents to answer this.
```

This design reduces hallucination risk and makes the assistant suitable for enterprise-style policy and operations question answering.

---

## Setup Instructions

### 1. Install Ollama

Install Ollama from the official website:

```text
https://ollama.com
```

After installation, check that Ollama is available:

```bash
ollama --version
```

---

### 2. Pull Required Ollama Models

This project uses one Llama model for answer generation and one embedding model for vector search.

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Check that the models are installed:

```bash
ollama list
```

You should see models similar to:

```text
llama3.1
nomic-embed-text
```

---

### 3. Start Ollama

Usually Ollama runs automatically in the background. If needed, start it manually:

```bash
ollama serve
```

Keep this terminal open if Ollama is not already running.

---

### 4. Create a Virtual Environment

From the project folder:

```bash
python -m venv venv
```

Activate it.

For macOS/Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

---

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

If installing manually:

```bash
pip install streamlit langchain-core langchain-community langchain-ollama langchain-text-splitters faiss-cpu pypdf pandas python-dotenv
```

---

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The app will open in the browser.

---

## Using the App

### Option 1: Use Sample Airline Policy

1. Open the Streamlit app.
2. Select **Use sample airline policy** from the sidebar.
3. Click **Create / Update Vector Index**.
4. Ask a question in the input box.

Example:

```text
What should a passenger do if baggage is delayed?
```

Expected answer:

```text
If checked baggage is delayed, passengers should report the issue at the airport baggage service counter before leaving the airport. A reference number will be issued for tracking.
```

---

### Option 2: Upload Your Own PDF

1. Upload one or more airline policy PDF files.
2. Click **Create / Update Vector Index**.
3. Ask questions related to the uploaded documents.
4. View the generated answer and retrieved source context.

---

## Example Questions

```text
What is the carry-on baggage policy?
What should a passenger do if baggage is delayed?
When can a passenger get a refund?
How can passengers contact customer support?
How should passenger information be handled?
What should employees do before using internal AI tools for operational decisions?
```

---

## Hallucination Testing

The assistant is designed to avoid answering questions that are not supported by the uploaded documents.

Try asking unsupported questions:

```text
What is the baggage fee for international economy class?
Which aircraft model is used for Delhi to Chicago flights?
What meals are served in business class?
Who is the CEO of the airline?
What is the exact loyalty status requirement for free checked baggage?
```

Expected response:

```text
I do not have enough information in the uploaded documents to answer this.
```

---

## Evaluation Questions

The file `evaluation_questions.md` contains two groups of questions:

1. **Grounded Questions**  
   These should be answered using the uploaded or sample documents.

2. **Hallucination Test Questions**  
   These should not be answered unless the document contains the required information.

This helps evaluate:

- factual accuracy
- context retention
- retrieval quality
- unsupported-query handling
- hallucination reduction
- prompt-injection awareness

---

## Key Files

### `app.py`

Main Streamlit application. Handles the user interface, document upload, indexing, and question answering.

### `src/document_loader.py`

Loads PDF and text documents. Splits documents into smaller chunks for retrieval.

### `src/vector_store.py`

Creates and loads the FAISS vector store using local Ollama embeddings.

### `src/rag_chain.py`

Retrieves relevant document chunks and sends them to the local Llama model for grounded answer generation.

### `src/prompts.py`

Contains the hallucination-aware RAG prompt.

### `data/sample_airline_policy.txt`

Sample airline policy document for testing the app without uploading PDFs.

### `evaluation_questions.md`

Contains grounded and unsupported questions for testing the system.

---

## Model Configuration

The default Llama model is set in:

```text
src/rag_chain.py
```

Default:

```python
LLAMA_MODEL = "llama3.1"
```

The default embedding model is set in:

```text
src/vector_store.py
```

Default:

```python
EMBEDDING_MODEL = "nomic-embed-text"
```

To use a smaller and faster model, pull it:

```bash
ollama pull llama3.2:3b
```

Then update `src/rag_chain.py`:

```python
LLAMA_MODEL = "llama3.2:3b"
```

---

## Troubleshooting

### Error: `No module named langchain_ollama`

Install the missing package:

```bash
pip install langchain-ollama
```

---

### Error: `No module named langchain.schema`

Use the newer import:

```python
from langchain_core.documents import Document
```

instead of:

```python
from langchain.schema import Document
```

---

### Error: `No module named langchain.chains`

This project avoids the older `RetrievalQA` import and uses a custom RAG flow instead. Make sure `src/rag_chain.py` does not import:

```python
from langchain.chains import RetrievalQA
```

---

### Error: Ollama connection failed

Start Ollama:

```bash
ollama serve
```

Then run the app again.

---

### Error: Model not found

Pull the required models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

---

### FAISS installation issue

Try:

```bash
pip install faiss-cpu
```

If it fails, use Python 3.10 or Python 3.11.

---

## Skills Demonstrated

This project demonstrates practical experience in:

- Retrieval-Augmented Generation
- Local LLM application development
- Document intelligence
- Semantic search
- Vector databases
- Prompt engineering
- Source-grounded generation
- Hallucination reduction
- Prompt-injection awareness
- Streamlit application development
- Enterprise AI prototyping
- Privacy-aware AI design

---

## Resume Bullets

```latex
\resumeProjectHeading
{\textbf{Airline Enterprise RAG Assistant} $|$ \emph{Python, LangChain, Ollama, Llama, FAISS, Streamlit}}{}

\resumeItemListStart

\resumeItem{Built a local airline-domain Retrieval-Augmented Generation assistant for answering questions from policy and operations documents using Llama, Ollama, FAISS, and semantic search.}

\resumeItem{Implemented document ingestion, text extraction, chunking, local embedding generation, vector indexing, and source-aware retrieval for grounded question answering.}

\resumeItem{Designed hallucination-reduction prompting and evaluation questions to test factual accuracy, context retention, unsupported-query handling, and prompt-injection awareness.}

\resumeItemListEnd
```

---

## Future Improvements

- Add support for DOCX and HTML documents
- Add metadata filtering by document type or policy category
- Add chat history
- Add user authentication
- Add retrieval score display
- Add batch evaluation script
- Add answer quality scoring
- Add support for multiple vector stores
- Add Docker deployment
- Add FastAPI backend
- Add admin dashboard for uploaded documents

---

## Project Purpose

This project was built to demonstrate how an enterprise airline company could use a local RAG system to answer internal policy, customer support, and operations questions from trusted documents.

It focuses on grounded answers, privacy-aware local inference, document intelligence, source-aware retrieval, and hallucination-aware AI design.