"""Build the LLM and the conversational retrieval chain."""

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI

from src import config

# Rewrites follow-up questions into standalone ones using the chat history
CONTEXTUALIZE_PROMPT = (
    "Given the chat history and the latest user question, rewrite the "
    "question so it can be understood without the history. Do not answer "
    "it, just reformulate it if needed, otherwise return it as is."
)

# Answers strictly from the retrieved document context
QA_PROMPT = (
    "You are an assistant answering questions about the user's documents. "
    "Use the following retrieved context to answer. If the answer is not "
    "in the context, say you don't know. Keep answers concise.\n\n{context}"
)


def build_llm(provider, model, api_key, temperature=0.2):
    """Return the chat model for the chosen provider."""
    if provider == "OpenAI":
        return ChatOpenAI(model=model, api_key=api_key, temperature=temperature)
    if provider == "Google":
        return ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=temperature
        )
    endpoint = HuggingFaceEndpoint(
        repo_id=model,
        huggingfacehub_api_token=api_key,
        temperature=temperature,
        max_new_tokens=512,
    )
    return ChatHuggingFace(llm=endpoint)


def build_chain(vectorstore, provider, model, api_key, temperature=0.2):
    """Wire retriever + LLM into a history-aware RAG chain."""
    llm = build_llm(provider, model, api_key, temperature)
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVER_K})

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", QA_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    return create_retrieval_chain(history_aware_retriever, qa_chain)
