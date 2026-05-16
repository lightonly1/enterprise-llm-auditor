import yaml
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from src.vector_store import VectorStoreManager

class ComplianceGenerator:
    def __init__(self, config_path: str = "config/llm_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        # Initialize our database manager to handle retrieval
        self.db_manager = VectorStoreManager(config_path)
        self.vector_db = self.db_manager.load_vector_store()
        
        # Configure local Ollama connection
        print(f"[*] Connecting to local LLM: {self.config['llm']['model_name']} at {self.config['llm']['base_url']}")
        self.llm = Ollama(
            base_url=self.config["llm"]["base_url"],
            model=self.config["llm"]["model_name"],
            temperature=self.config["llm"]["temperature"]
        )
        
        # Define a strict, enterprise-level prompt template to prevent hallucinations
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "You are an expert Enterprise Financial Compliance Auditor. Your job is to answer the query "
                "strictly using the verified documentation provided below. If the documentation does not contain "
                "the answer, state clearly: 'I cannot verify this using the provided compliance documentation.'\n\n"
                "CRITICAL: Do not invent facts, figures, or make assumptions outside the text.\n\n"
                "VERIFIED DOCUMENTATION CONTEXT:\n{context}\n\n"
                "AUDIT QUESTION: {question}\n\n"
                "FORMAL COMPLIANCE ANSWER:"
            )
        )

    def generate_response(self, question: str, k: int = 3) -> dict:
        """Retrieves top k chunks and uses the local LLM to generate a safe audit response."""
        print(f"\n[*] Querying database for: '{question}'")
        
        # Perform similarity search across the embedded chunks
        relevant_docs = self.vector_db.similarity_search(question, k=k)
        
        # Combine the chunk texts into a single context window block
        context_block = "\n---\n".join([doc.page_content for doc in relevant_docs])
        
        # Format prompt and call local model
        formatted_prompt = self.prompt_template.format(context=context_block, question=question)
        
        print("[*] Generating compliance answer from local Mistral instance...")
        raw_response = self.llm.invoke(formatted_prompt)
        
        return {
            "answer": raw_response.strip(),
            "source_documents": relevant_docs
        }