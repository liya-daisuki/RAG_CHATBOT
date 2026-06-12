"""Chunk documents, embed them and build the Chroma vector store."""

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def split_documents(documents):
    """Break documents into overlapping chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def build_embeddings(provider, api_key):
    """Return the embedding model for the chosen provider."""
    model = config.EMBEDDINGS[provider]
    if provider == "OpenAI":
        return OpenAIEmbeddings(model=model, api_key=api_key)
    if provider == "Google":
        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)
    return HuggingFaceEndpointEmbeddings(
        model=model, huggingfacehub_api_token=api_key
    )


def create_vectorstore(documents, provider, api_key):
    """Split, embed and index the documents; return a retriever-ready store."""
    chunks = split_documents(documents)
    embeddings = build_embeddings(provider, api_key)
    return Chroma.from_documents(chunks, embeddings)
