"""
Iron Maiden RAG Pipeline
Basic retrieval-augmented generation over the Iron Maiden knowledge base.
"""

import tempfile

from core import embeddings_model, llm
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

KB_PATH = "iron_maiden_kb.txt"


def create_kb():
    with open(KB_PATH, "r") as f:
        content = f.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(page_content=content, metadata={"source": KB_PATH})
    chunks = splitter.split_documents([doc])
    logger.info(f"Created {len(chunks)} chunks from knowledge base")

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory=tempfile.mkdtemp(),
    )


def demo_basic_rag():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 5})

    prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following context:

{context}

Question: {question}

Answer concisely. If the answer is not in the context, say "I don't know."
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    questions = [
        # On-topic
        "Who founded Iron Maiden?",
        "Who is Eddie the Head?",
        "What recurring themes appear in Iron Maiden's lyrics?",
        "What does Bruce Dickinson do besides singing?",
        "How many albums have Iron Maiden sold worldwide?",
        "What is the World Slavery Tour?",
        # Off-topic — should trigger "I don't know"
        "What is LangChain?",
        "Who won the 2024 FIFA World Cup?",
        "What is the capital of Australia?",
    ]

    logger.info("Starting Iron Maiden RAG demo")
    for q in questions:
        answer = rag_chain.invoke(q)
        logger.info(f"Q: {q}")
        logger.info(f"A: {answer}")


if __name__ == "__main__":
    demo_basic_rag()
