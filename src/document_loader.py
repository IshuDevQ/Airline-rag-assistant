import os
import tempfile
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_documents(uploaded_files) -> List[Document]:
    """
    Loads PDF files uploaded through Streamlit and converts them into LangChain documents.
    """
    all_documents = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name

        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        all_documents.extend(documents)

        os.remove(temp_file_path)

    return all_documents


def load_text_file(file_path: str) -> List[Document]:
    """
    Loads a local text file.
    Useful for sample demo data.
    """
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = file_path

    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150
) -> List[Document]:
    """
    Splits documents into smaller overlapping chunks for better retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks
