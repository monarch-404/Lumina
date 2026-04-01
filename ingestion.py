import os
import tempfile
import zipfile
import logging
from langchain_core.documents import Document
from langchain_community.document_loaders import YoutubeLoader, WebBaseLoader, PyPDFLoader, TextLoader

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ContentIngestor:
    """
    A unified engine to extract text from web links and local uploaded files.
    """
    
    @staticmethod
    def identify_source_type(url: str) -> str:
        """Determines the type of content based on the URL."""
        if "youtube.com" in url or "youtu.be" in url:
            return "youtube"
        elif url.lower().endswith(".pdf"):
            return "pdf"
        else:
            return "webpage"

    def extract_content(self, url: str) -> list[Document]:
        """
        Routes the URL to the correct LangChain loader and returns standard Documents.
        """
        source_type = self.identify_source_type(url)
        logger.info(f"Identified source type: {source_type.upper()} for URL: {url}")
        
        try:
            if source_type == "youtube":
                return self._process_youtube(url)
            elif source_type == "pdf":
                return self._process_pdf(url)
            else:
                return self._process_webpage(url)
                
        except Exception as e:
            logger.error(f"Failed to ingest content from {url}. Error: {str(e)}")
            return [Document(page_content=f"Error extracting content: {str(e)}", metadata={"source": url})]

    def extract_from_file(self, uploaded_file) -> list[Document]:
        """
        Handles files uploaded directly via the Streamlit UI.
        Saves them to a temporary directory, parses them, and cleans up.
        """
        logger.info(f"Processing uploaded file: {uploaded_file.name}")
        file_extension = uploaded_file.name.split(".")[-1].lower()
        
        # Create a temporary file to store the upload so LangChain can read it from disk
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        docs = []
        try:
            if file_extension == "pdf":
                loader = PyPDFLoader(temp_path)
                docs = loader.load()
                
            elif file_extension in ["txt", "md", "csv"]:
                loader = TextLoader(temp_path)
                docs = loader.load()
                
            elif file_extension == "zip":
                docs = self._process_zip(temp_path)
                
            else:
                return [Document(page_content=f"Unsupported file type: {file_extension}", metadata={"source": uploaded_file.name})]
                
        except Exception as e:
            logger.error(f"Error processing file {uploaded_file.name}: {str(e)}")
            return [Document(page_content=f"Error extracting content: {str(e)}", metadata={"source": uploaded_file.name})]
            
        finally:
            # Always clean up the temp file to prevent memory/disk leaks
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
        # Add the original filename to the metadata for citations
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
            
        return docs

    def _process_zip(self, zip_path: str) -> list[Document]:
        """Extracts text from PDFs and TXT files inside a compressed ZIP archive."""
        docs = []
        extract_dir = tempfile.mkdtemp()
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith('.pdf'):
                    docs.extend(PyPDFLoader(file_path).load())
                elif file.endswith(('.txt', '.md', '.csv')):
                    docs.extend(TextLoader(file_path).load())
                    
        return docs

    def _process_youtube(self, url: str) -> list[Document]:
        """Extracts the transcript from a YouTube video."""
        loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
        return loader.load()

    def _process_pdf(self, url: str) -> list[Document]:
        """Extracts text from a direct PDF link."""
        loader = PyPDFLoader(url)
        return loader.load()

    def _process_webpage(self, url: str) -> list[Document]:
        """Scrapes standard text from an article, blog, or general webpage."""
        loader = WebBaseLoader(url)
        return loader.load()