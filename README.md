# RAG Chatbot

Chat with your own documents. This app uses Retrieval Augmented Generation (RAG)
to ground LLM answers in files you upload, so responses stay accurate and
up to date instead of relying only on the model's training data.

## Features

- Upload documents in **txt, pdf, csv or docx** format
- Choose between **OpenAI**, **Google Generative AI** and **Hugging Face** models
- Conversational memory — ask follow-up questions naturally
- Documents are chunked, embedded and stored in a **Chroma** vector store
- Simple chat UI built with **Streamlit**

## Tech stack

Python · LangChain · OpenAI · Google Generative AI · Hugging Face · ChromaDB · Streamlit

## Setup

```bash
git clone https://github.com/liya-daisuki/RAG_CHATBOT.git
cd RAG_CHATBOT

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add the API key for the provider you want
to use. Keys can also be entered directly in the app sidebar.

## Run

```bash
streamlit run app.py
```

Then in the browser:

1. Pick a provider and model in the sidebar
2. Upload one or more documents and click **Process**
3. Ask questions about your documents in the chat

## How it works

1. **Load** — uploaded files are parsed with format-specific LangChain loaders
2. **Split** — text is chunked with overlap so context isn't lost at boundaries
3. **Embed** — chunks are embedded and stored in a Chroma vector store
4. **Retrieve** — each question pulls the most relevant chunks
5. **Generate** — the LLM answers using the retrieved context plus chat history
