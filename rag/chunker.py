"""
chunker.py  –  Split documents into chunks using various strategies.
Strategies:
  - fixed       : CharacterTextSplitter  (fixed size, no overlap)
  - overlapping : CharacterTextSplitter  (fixed size + overlap)
  - recursive   : RecursiveCharacterTextSplitter  (smart splits on \\n\\n, \\n, space)
  - token       : TokenTextSplitter      (splits by token count via tiktoken)
  - semantic    : SemanticChunker        (OpenAI embeddings – groups similar sentences)
"""

from typing import List, Literal, Optional
from langchain.schema import Document
from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

ChunkStrategy = Literal["fixed", "overlapping", "recursive", "token", "semantic"]


def chunk_documents(
    documents: List[Document],
    strategy: ChunkStrategy = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    openai_api_key: Optional[str] = None,
) -> List[Document]:
    """
    Split a list of LangChain Documents into smaller chunks.

    Parameters
    ----------
    documents      : Source documents from the loader
    strategy       : Chunking strategy name
    chunk_size     : Target chunk size (chars or tokens depending on strategy)
    chunk_overlap  : Number of chars/tokens to overlap between chunks
    openai_api_key : Required only for 'semantic' strategy
    """

    if strategy == "fixed":
        splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=chunk_size,
            chunk_overlap=0,
            length_function=len,
        )

    elif strategy == "overlapping":
        splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    elif strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    elif strategy == "token":
        splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    elif strategy == "semantic":
        # Requires langchain-experimental
        try:
            from langchain_experimental.text_splitter import SemanticChunker
            from langchain_openai import OpenAIEmbeddings

            if not openai_api_key:
                raise ValueError("OpenAI API key is required for semantic chunking.")
            embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
            splitter = SemanticChunker(embeddings)
        except ImportError:
            raise ImportError(
                "Install langchain-experimental for semantic chunking: "
                "pip install langchain-experimental"
            )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    chunks = splitter.split_documents(documents)
    return chunks


def get_strategy_description(strategy: ChunkStrategy) -> str:
    descriptions = {
        "fixed": "Fixed-size splits on newlines — no overlap. Fast, simple.",
        "overlapping": "Fixed-size splits with character overlap — reduces boundary loss.",
        "recursive": "Smart recursive splits (paragraphs → lines → words). Best general-purpose.",
        "token": "Splits by token count (via tiktoken) — ideal for LLM context limits.",
        "semantic": "Groups semantically similar sentences using OpenAI embeddings — highest quality, slowest.",
    }
    return descriptions.get(strategy, "")
