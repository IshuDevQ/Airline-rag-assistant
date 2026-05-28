import os

import streamlit as st

from src.document_loader import (
    load_pdf_documents,
    load_text_file,
    split_documents
)
from src.vector_store import (
    create_vectorstore,
    load_vectorstore,
    vectorstore_exists
)
from src.rag_chain import build_rag_chain, ask_question


st.set_page_config(
    page_title="Airline Enterprise RAG Assistant",
    page_icon="✈️",
    layout="wide"
)


st.title("Airline Enterprise RAG Assistant using Local Llama")

st.markdown(
    """
    This application demonstrates a local Retrieval-Augmented Generation pipeline
    for answering questions from airline policy and operations documents.

    It uses **Llama through Ollama** instead of external commercial LLM APIs.
    """
)


with st.sidebar:
    st.header("Project Features")

    st.markdown(
        """
        - Local Llama model through Ollama  
        - Local embeddings using Ollama  
        - PDF document ingestion  
        - Text chunking  
        - FAISS vector search  
        - Source-aware retrieval  
        - Hallucination-reduction prompt  
        - Prompt-injection awareness  
        """
    )

    st.divider()

    st.header("Required Ollama Models")

    st.code(
        """
ollama pull llama3.1
ollama pull nomic-embed-text
        """,
        language="bash"
    )

    st.divider()

    st.header("Indexing Options")

    use_sample_data = st.checkbox("Use sample airline policy", value=False)

    uploaded_files = st.file_uploader(
        "Upload airline policy PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    index_button = st.button("Create / Update Vector Index")


if index_button:
    documents = []

    if use_sample_data:
        sample_path = "data/sample_airline_policy.txt"

        if os.path.exists(sample_path):
            sample_docs = load_text_file(sample_path)
            documents.extend(sample_docs)
        else:
            st.error("Sample policy file not found in data folder.")
            st.stop()

    if uploaded_files:
        pdf_docs = load_pdf_documents(uploaded_files)
        documents.extend(pdf_docs)

    if not documents:
        st.warning("Please upload at least one PDF or select sample airline policy.")
        st.stop()

    with st.spinner("Splitting documents into chunks..."):
        chunks = split_documents(documents)

    with st.spinner("Creating FAISS vector index using local Ollama embeddings..."):
        try:
            create_vectorstore(chunks)
            st.success(f"Vector index created successfully with {len(chunks)} chunks.")
        except Exception as e:
            st.error("Failed to create vector index. Make sure Ollama is running and nomic-embed-text is installed.")
            st.exception(e)


st.divider()

st.subheader("Ask a Question")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What should a passenger do if baggage is delayed?"
)


if question:
    if not vectorstore_exists():
        st.warning("Please create a vector index first using the sidebar.")
        st.stop()

    with st.spinner("Retrieving relevant context and generating answer with Llama..."):
        try:
            vectorstore = load_vectorstore()
            qa_chain = build_rag_chain(vectorstore)
            result = ask_question(qa_chain, question)
        except Exception as e:
            st.error("Failed to generate answer. Make sure Ollama is running and llama3.1 is installed.")
            st.exception(e)
            st.stop()

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Retrieved Source Context")

    for idx, source_doc in enumerate(result["sources"], start=1):
        with st.expander(f"Source {idx}"):
            st.write(source_doc.page_content)

            metadata = source_doc.metadata
            if metadata:
                st.caption(f"Metadata: {metadata}")
