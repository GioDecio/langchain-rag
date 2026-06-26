import os
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from loguru import logger

load_dotenv()


def load_text_file():
    # Create a temporary text file for demonstration
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(
            b"Hello, this is a sample text file.\nThis file is used to demonstrate the TextLoader."
        )
        temp_file_path = temp_file.name

    try:
        # Load the text file using TextLoader
        loader = TextLoader(temp_file_path)
        documents = loader.load()

        logger.info(f"Loaded {len(documents)} document(s)")
        logger.info(f"Content preview: {documents[0].page_content[:100]}...")
        logger.info(f"Metadata: {documents[0].metadata}")

        # Print the loaded documents
        # for doc in documents:
        #     logger.info("Document Content:")
        #     logger.info(doc)
        #     logger.info(doc.page_content)
    finally:
        # Clean up the temporary file
        os.remove(temp_file_path)


def web_loader():
    loader = WebBaseLoader(
        "https://en.wikipedia.org/wiki/Web_scraping", bs_kwargs={"parse_only": None}
    )
    documents = loader.load()

    logger.info(f"Loaded {len(documents)} document(s) from web")
    logger.info(f"Source: {documents[0].metadata.get('source', 'N/A')}")
    logger.info(f"Content length: {len(documents[0].page_content)} characters")
    logger.info(f"Preview: {documents[0].page_content[:200]}...")


def lazy_loader():

    # Create temp directory with sample files
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample files
        for i in range(5):
            path = Path(tmpdir) / f"doc_{i}.txt"
            path.write_text(f"This is document {i}. It contains sample content.")

        loader = DirectoryLoader(tmpdir, glob="*.txt", loader_cls=TextLoader)

        logger.info("Initialized lazy loader for directory:", tmpdir)
        for doc in loader.lazy_load():
            logger.info("Document Content Preview:", doc.page_content[:50], "...")
            logger.info("Metadata:", doc.metadata["source"])


def doc_structure():
    doc = Document(
        page_content="This is a sample document.",
        metadata={
            "source": "manual_creation.txt",
            "author": "Paulo",
            "length": 30,
            "tags": ["sample", "test"],
            "created_at": "2024-06-01",
        },
    )

    logger.info("Document Structure:")
    logger.info(f"  page_content (type): {type(doc.page_content)}")
    logger.info(f"  page_content: {doc.page_content}")
    logger.info(f"  metadata: {doc.metadata}")


def pdf_loader(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    logger.info(f"Loaded {len(documents)} document(s) from PDF")
    for i, doc in enumerate(documents):
        logger.info(f"Document {i+1} Content Preview: {doc.page_content[:100]}...")
        logger.info(f"Metadata: {doc.metadata}")


if __name__ == "__main__":
    # load_text_file()
    # web_loader()
    # lazy_loader()
    # doc_structure()
    pdf_loader("./docs/langchain_demo.pdf")
