"""
loader.py  –  Load documents from uploaded files.
Supports: PDF, DOCX, TXT, MD, CSV
"""

import os
import tempfile
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
)
from langchain.schema import Document


SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".csv": CSVLoader,
}


def load_uploaded_file(uploaded_file) -> List[Document]:
    """
    Accept a Streamlit UploadedFile, save it to a temp path,
    then load it with the appropriate LangChain loader.
    """
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Write the uploaded bytes to a temp file so loaders can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        loader_cls = SUPPORTED_EXTENSIONS[suffix]
        loader = loader_cls(tmp_path)
        documents = loader.load()
        # Attach the original filename as metadata
        for doc in documents:
            doc.metadata["source_filename"] = uploaded_file.name
        return documents
    finally:
        os.unlink(tmp_path)
