"""
vectorstore.py  –  Build and load vector stores.
Supports: ChromaDB (local) and MongoDB Atlas Vector Search.
"""

import os
from typing import List, Literal
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings

VectorBackend = Literal["chroma", "mongodb"]


def get_embeddings(openai_api_key: str) -> OpenAIEmbeddings:
    """Return OpenAI text-embedding-3-small embeddings model."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=openai_api_key,
    )


# ──────────────────────────────────────────────────────────────────────────────
# ChromaDB  (local, no account needed)
# ──────────────────────────────────────────────────────────────────────────────

def build_chroma_store(
    chunks: List[Document],
    embeddings: OpenAIEmbeddings,
    persist_dir: str = "./chroma_db",
    collection_name: str = "rag_collection",
):
    """Create (or overwrite) a Chroma collection from chunks."""
    from langchain_chroma import Chroma

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return vectorstore


def load_chroma_store(
    embeddings: OpenAIEmbeddings,
    persist_dir: str = "./chroma_db",
    collection_name: str = "rag_collection",
):
    """Load an existing Chroma collection from disk."""
    from langchain_chroma import Chroma

    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=collection_name,
    )


# ──────────────────────────────────────────────────────────────────────────────
# MongoDB Atlas Vector Search
# ──────────────────────────────────────────────────────────────────────────────

def build_mongodb_store(
    chunks: List[Document],
    embeddings: OpenAIEmbeddings,
    mongodb_uri: str,
    db_name: str,
    collection_name: str,
    index_name: str = "vector_index",
):
    """
    Insert chunks into MongoDB Atlas and create a vector search index.
    NOTE: You must create the Atlas Search index manually in the MongoDB UI
    (or via the Atlas API) with the field 'embedding' of type 'knnVector'.
    """
    from langchain_mongodb import MongoDBAtlasVectorSearch
    from pymongo import MongoClient

    client = MongoClient(mongodb_uri)
    collection = client[db_name][collection_name]

    vectorstore = MongoDBAtlasVectorSearch.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection=collection,
        index_name=index_name,
    )
    return vectorstore


def load_mongodb_store(
    embeddings: OpenAIEmbeddings,
    mongodb_uri: str,
    db_name: str,
    collection_name: str,
    index_name: str = "vector_index",
):
    """Connect to an existing MongoDB Atlas vector store."""
    from langchain_mongodb import MongoDBAtlasVectorSearch
    from pymongo import MongoClient

    client = MongoClient(mongodb_uri)
    collection = client[db_name][collection_name]

    return MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=index_name,
    )
