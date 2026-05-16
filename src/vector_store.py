import yaml
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

class VectorStoreManager:
    def __init__(self, config_path: str = "config/llm_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.model_name = self.config["embeddings"]["model_name"]
        self.device = self.config["system"]["device"]
        self.persist_directory = self.config["vector_store"]["persist_directory"]
        self.collection_name = self.config["vector_store"]["collection_name"]
        
        print(f"[*] Initializing embedding engine: {self.model_name} on {self.device}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': self.device}
        )

    def create_and_store_embeddings(self, chunks: List[Document]) -> Chroma:
        """Embeds text chunks and indexes them inside local ChromaDB."""
        print(f"[*] Writing {len(chunks)} chunks to vector database store at: {self.persist_directory}")
        
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name
        )
        vector_db.persist()
        print("[+] Vector database successfully updated and persisted locally.")
        return vector_db

    def load_vector_store(self) -> Chroma:
        """Loads the existing persisted vector database for querying."""
        return Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )