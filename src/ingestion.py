import os
import yaml
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentIngestionPipeline:
    def __init__(self, config_path: str = "config/llm_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.chunk_size = self.config["processing"]["chunk_size"]
        self.chunk_overlap = self.config["processing"]["chunk_overlap"]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len
        )

    def load_pdf(self, file_path: str) -> List[Document]:
        """Extract pages from a target PDF."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target PDF file not found at: {file_path}")
        
        print(f"[*] Extracting raw text from: {os.path.basename(file_path)}")
        loader = PyPDFLoader(file_path)
        return loader.load()

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Chunks extracted text blocks for the vector database."""
        print(f"[*] Parsing {len(documents)} document pages into sub-chunks...")
        chunks = self.text_splitter.split_documents(documents)
        print(f"[+] Chunking successful. Total text chunks generated: {len(chunks)}")
        return chunks

if __name__ == "__main__":
    pipeline = DocumentIngestionPipeline()
    print("[+] Ingestion engine compiled successfully.")