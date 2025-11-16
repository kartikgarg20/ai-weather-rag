"""PDF loader and document processing for RAG."""
from typing import List
from pathlib import Path
from PyPDF2 import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.cfg.setting import get_settings
import logging

# Prefer pypdf if available, else fall back to PyPDF2
try:
    from pypdf import PdfReader as _PdfReader  # type: ignore
    _PDF_LIB = "pypdf"
except Exception:
    try:
        from PyPDF2 import PdfReader as _PdfReader  # type: ignore
        _PDF_LIB = "PyPDF2"
    except Exception:
        _PdfReader = None
        _PDF_LIB = None

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.cfg.setting import get_settings

logger = logging.getLogger(__name__)


class PDFLoader:
    """Load and process PDF documents."""

    def __init__(self, pdf_path: str = None):
        """Initialize PDF loader."""
        self.settings = get_settings()
        self.pdf_path = pdf_path or self.settings.PDF_FILE
        self.chunk_size = getattr(self.settings, "PDF_CHUNK_SIZE", 500)
        self.chunk_overlap = getattr(self.settings, "PDF_CHUNK_OVERLAP", 50)

        # sensible separators; avoid empty string separator which can cause issues
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " "],
        )

    def load(self) -> List[Document]:
        """Load PDF and extract text. Returns one Document per page (page_content may be empty)."""
        if _PdfReader is None:
            logger.error("No PDF library available (install 'pypdf' or 'PyPDF2').")
            return []

        if not Path(self.pdf_path).exists():
            logger.error(f"PDF file not found: {self.pdf_path}")
            return []

        try:
            logger.info(f"Loading PDF ({_PDF_LIB}): {self.pdf_path}")

            # Open the file in binary mode and pass the file-handle to PdfReader.
            # This aligns with tests that patch builtins.open and PyPDF2.PdfReader.
            with open(self.pdf_path, "rb") as fh:
                reader = _PdfReader(fh)

                documents: List[Document] = []

                # Different readers expose pages similarly; iterate defensively
                pages = getattr(reader, "pages", None)
                if pages is None:
                    # older PyPDF2 fallback: use range over numPages and getPage
                    num_pages = getattr(reader, "numPages", None) or getattr(reader, "getNumPages", None)
                    if callable(num_pages):
                        try:
                            num_pages = num_pages()
                        except Exception:
                            num_pages = None

                    if num_pages is None:
                        # best-effort: iterate reader object
                        try:
                            pages_iter = list(reader)
                        except Exception:
                            pages_iter = []
                    else:
                        pages_iter = []
                        for i in range(int(num_pages)):
                            try:
                                pages_iter.append(reader.getPage(i))
                            except Exception:
                                pages_iter.append(None)
                else:
                    pages_iter = pages

                for page_num, page in enumerate(pages_iter):
                    text = ""
                    if page is None:
                        text = ""
                    else:
                        try:
                            # new API: extract_text(); older variants may have extractText()
                            if hasattr(page, "extract_text"):
                                text = page.extract_text() or ""
                            elif hasattr(page, "extractText"):
                                text = page.extractText() or ""
                            else:
                                # fallback: try str(page)
                                text = str(page) or ""
                        except Exception as e:
                            logger.debug("Error extracting text from page %s: %s", page_num, e)
                            text = ""

                    # Ensure text is a string
                    if text is None:
                        text = ""

                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": str(Path(self.pdf_path).name),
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