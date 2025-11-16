"""PDF loader and document processing for RAG."""
from typing import List
from pathlib import Path
from PyPDF2 import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.cfg.setting import get_settings
import logging

logger = logging.getLogger(__name__)


class PDFLoader:
    """Load and process PDF documents."""

    def __init__(self, pdf_path: str = None):
        """Initialize PDF loader."""
        self.settings = get_settings()
        self.pdf_path = pdf_path or self.settings.PDF_FILE
        self.chunk_size = self.settings.PDF_CHUNK_SIZE
        self.chunk_overlap = self.settings.PDF_CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def load(self) -> List[Document]:
        """Load PDF and extract text."""
        if not Path(self.pdf_path).exists():
            logger.error(f"PDF file not found: {self.pdf_path}")
            return []

        try:
            logger.info(f"Loading PDF: {self.pdf_path}")
            with open(self.pdf_path, "rb") as file:
                pdf_reader = PdfReader(file)
                documents = []
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": str(self.pdf_path),
                                "page": page_num,
                            },
                        )
                        documents.append(doc)
                
                logger.info(f"Extracted {len(documents)} pages from PDF")
                return documents

        except Exception as e:
            logger.error(f"Error loading PDF: {e}")
            return []

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        if not documents:
            logger.warning("No documents to split")
            return []

        try:
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Split documents into {len(chunks)} chunks")
            return chunks

        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            return []

    def load_and_split(self) -> List[Document]:
        """Load PDF and split into chunks."""
        documents = self.load()
        return self.split_documents(documents)
