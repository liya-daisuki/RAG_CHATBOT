"""Streamlit UI for the RAG chatbot."""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from src import config
from src.chain import build_chain
from src.document_loader import load_documents
from src.vectorstore import create_vectorstore

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="📚")
st.title("📚 Chat with your documents")


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chain" not in st.session_state:
        st.session_state.chain = None


def sidebar():
    """Provider, model and document settings. Returns user choices."""
    with st.sidebar:
        st.header("Settings")

        provider = st.selectbox("Provider", list(config.MODELS.keys()))
        model = st.selectbox("Model", config.MODELS[provider])
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

        api_key = st.text_input(
            "API key",
            type="password",
            value=os.getenv(config.API_KEY_ENV[provider], ""),
            help=f"Or set {config.API_KEY_ENV[provider]} in your .env file",
        )

        st.divider()
        files = st.file_uploader(
            "Upload documents",
            type=[ext.lstrip(".") for ext in config.SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
        )
        process = st.button("Process", use_container_width=True)

    return provider, model, temperature, api_key, files, process


def process_documents(files, provider, model, api_key, temperature):
    if not api_key:
        st.sidebar.error("Please enter an API key.")
        return
    if not files:
        st.sidebar.error("Please upload at least one document.")
        return

    with st.spinner("Processing documents..."):
        documents = load_documents(files)
        if not documents:
            st.sidebar.error("Could not read any of the uploaded files.")
            return
        vectorstore = create_vectorstore(documents, provider, api_key)
        st.session_state.chain = build_chain(
            vectorstore, provider, model, api_key, temperature
        )
        st.session_state.messages = []

    st.sidebar.success(f"Indexed {len(documents)} document(s). Ask away!")


def chat():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return

    if st.session_state.chain is None:
        st.warning("Upload and process documents first.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Rebuild history in LangChain message format
    history = []
    for message in st.session_state.messages[:-1]:
        cls = HumanMessage if message["role"] == "user" else AIMessage
        history.append(cls(content=message["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.chain.invoke(
                {"input": question, "chat_history": history}
            )
        answer = result["answer"]
        st.markdown(answer)

        sources = {doc.metadata.get("source", "?") for doc in result["context"]}
        if sources:
            st.caption("Sources: " + ", ".join(sorted(sources)))

    st.session_state.messages.append({"role": "assistant", "content": answer})


def main():
    init_state()
    provider, model, temperature, api_key, files, process = sidebar()
    if process:
        process_documents(files, provider, model, api_key, temperature)
    chat()


if __name__ == "__main__":
    main()
