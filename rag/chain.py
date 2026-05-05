"""
chain.py  –  Build the LangChain RAG QA chain with memory.
"""

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on
the provided document context. If the answer is not found in the context, say:
"I couldn't find that information in the uploaded document."

Context:
{context}

Chat History:
{chat_history}

Question: {question}
Helpful Answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT,
)


def build_qa_chain(vectorstore, openai_api_key: str, model: str = "gpt-4o-mini"):
    """
    Build a ConversationalRetrievalChain with memory.

    Parameters
    ----------
    vectorstore   : Any LangChain-compatible vector store
    openai_api_key: OpenAI API key
    model         : OpenAI chat model to use

    Returns
    -------
    (chain, memory)  – so the Streamlit app can inspect / clear memory
    """
    llm = ChatOpenAI(
        model=model,
        temperature=0.2,
        openai_api_key=openai_api_key,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        output_key="answer",
        verbose=False,
    )

    return chain, memory
