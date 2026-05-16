import os
import yaml
from datasets import Dataset
from ragas import evaluate
# FIX: Change answer_relevance to answer_relevancy
from ragas.metrics import faithfulness, answer_relevancy
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings

# Set a mock key to stop the code from crashing looking for a paid OpenAI account
os.environ["OPENAI_API_KEY"] = "mock-key-for-local-evaluation"

class LLMPerformanceEvaluator:
    def __init__(self, config_path: str = "config/llm_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        print("[*] Initializing local grading models for evaluation...")
        self.eval_llm = Ollama(
            base_url=self.config["llm"]["base_url"], 
            model=self.config["llm"]["model_name"]
        )
        self.eval_embeddings = HuggingFaceEmbeddings(
            model_name=self.config["embeddings"]["model_name"]
        )

    def execute_evaluation_suite(self):
        """Runs a verification metrics test over our RAG engine outputs."""
        print("[*] Compiling evaluation test cases...")
        
        test_data = {
            "question": [
                "What happens if there is non-compliance with regulations?"
            ],
            "contexts": [[
                "Non-compliance with laws and regulations may result in fines, litigation, or other consequences "
                "for the audited entity that may have a material effect on the financial statements."
            ]],
            "answer": [
                "Non-compliance with laws and regulations can cause material misstatements, resulting in litigation and fines."
            ]
        }
        
        dataset = Dataset.from_dict(test_data)
        
        print("[*] Computing Faithfulness and Relevance scores via local Mistral judge...")
        
        # FIX: Pass answer_relevancy inside the list here
        score_results = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=self.eval_llm,
            embeddings=self.eval_embeddings
        )
        
        return score_results