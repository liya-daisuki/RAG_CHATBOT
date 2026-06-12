"""Load uploaded files into LangChain documents."""

import tempfile
from pathlib import Path

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

# Map file extension to the right loader
LOADERS = {
    ".txt": TextLoader,
    ".pdf": PyPDFLoader,
    ".csv": CSVLoader,
    ".docx": Docx2txtLoader,
}


def load_documents(uploaded_files):
    """Parse Streamlit UploadedFile objects into a list of documents."""
    documents = []
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix.lower()
        loader_cls = LOADERS.get(suffix)
        if loader_cls is None:
            continue

        # Loaders need a real path, so spill the upload to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        try:
            kwargs = {"encoding": "utf-8"} if suffix in (".txt", ".csv") else {}
            docs = loader_cls(tmp_path, **kwargs).load()
            # Keep the original filename instead of the temp path
            for doc in docs:
                doc.metadata["source"] = uploaded.name
            documents.extend(docs)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return documents
