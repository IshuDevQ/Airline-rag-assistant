from typing import Dict, Any, List

from langchain_ollama import ChatOllama
from langchain_core.documents import Document

from src.prompts import AIRLINE_RAG_PROMPT


LLAMA_MODEL = "llama3.1"


def format_documents(documents: List[Document]) -> str:
    """
    Converts retrieved documents into one context string.
    """
    formatted_chunks = []

    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page", "N/A")

        formatted_chunks.append(
            f"Source {idx} | File: {source} | Page: {page}\n{doc.page_content}"
        )

    return "\n\n".join(formatted_chunks)


def build_rag_chain(vectorstore):
    """
    Builds a simple RAG object using FAISS retriever and local Llama through Ollama.
    This avoids older LangChain RetrievalQA imports.
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    llm = ChatOllama(
        model=LLAMA_MODEL,
        temperature=0
    )

    return {
        "retriever": retriever,
        "llm": llm
    }


def ask_question(qa_chain, question: str) -> Dict[str, Any]:
    """
    Retrieves relevant documents and sends the grounded prompt to Llama.
    """
    retriever = qa_chain["retriever"]
    llm = qa_chain["llm"]

    retrieved_docs = retriever.invoke(question)
    context = format_documents(retrieved_docs)

    prompt = AIRLINE_RAG_PROMPT.format(
        context=context,
        question=question
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": retrieved_docs
    }
