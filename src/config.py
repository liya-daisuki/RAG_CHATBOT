"""Central place for app settings and model choices."""

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 4

SUPPORTED_EXTENSIONS = [".txt", ".pdf", ".csv", ".docx"]

# Chat models per provider
MODELS = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
    "Google": ["gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.5-flash"],
    "HuggingFace": [
        "mistralai/Mistral-7B-Instruct-v0.3",
        "HuggingFaceH4/zephyr-7b-beta",
    ],
}

# Embedding models per provider
EMBEDDINGS = {
    "OpenAI": "text-embedding-3-small",
    "Google": "models/text-embedding-004",
    "HuggingFace": "sentence-transformers/all-MiniLM-L6-v2",
}

# Env var that holds the API key for each provider
API_KEY_ENV = {
    "OpenAI": "OPENAI_API_KEY",
    "Google": "GOOGLE_API_KEY",
    "HuggingFace": "HUGGINGFACEHUB_API_TOKEN",
}
