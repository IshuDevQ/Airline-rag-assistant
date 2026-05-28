import os
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings


VECTORSTORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL = "nomic-embed-text"


def get_embeddings():
    """
    Creates local embeddings using Ollama.
    Make sure the embedding model is installed:
    ollama pull nomic-embed-text
    """
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def create_vectorstore(documents: List[Document]) -> FAISS:
    """
    Creates a FAISS vector store from document chunks and saves it locally.
    """
    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)

    return vectorstore


def load_vectorstore() -> FAISS:
    """
    Loads an existing FAISS vector store from local storage.
    """
    embeddings = get_embeddings()

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


def vectorstore_exists() -> bool:
    """
    Checks whether a local FAISS vector store already exists.
    """
    index_file = os.path.join(VECTORSTORE_PATH, "index.faiss")
    pickle_file = os.path.join(VECTORSTORE_PATH, "index.pkl")

    return os.path.exists(index_file) and os.path.exists(pickle_file)
