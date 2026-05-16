import os
import sys

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def trigger_module_1():
    """Runs Module 1: Ingestion & Vector Storage Pipeline"""
    try:
        from src.ingestion import DocumentIngestionPipeline
        from src.vector_store import VectorStoreManager
        
        print("\n=== STARTING MODULE 1: INGESTION & EMBEDDING ENGINE ===")
        doc_dir = os.path.join("data", "documents")
        
        if not os.path.exists(doc_dir):
            os.makedirs(doc_dir)
            
        files = [f for f in os.listdir(doc_dir) if f.endswith('.pdf')]
        
        if not files:
            print(f"\n[-] ERROR: Please place at least one PDF file inside '{doc_dir}' before running.")
            return

        target_pdf = os.path.join(doc_dir, files[0])
        
        # Run Ingestion
        ingestion_pipeline = DocumentIngestionPipeline()
        raw_pages = ingestion_pipeline.load_pdf(target_pdf)
        text_chunks = ingestion_pipeline.split_documents(raw_pages)
        
        # Save to Local Vector Store
        db_manager = VectorStoreManager()
        db_manager.create_and_store_embeddings(text_chunks)
        print("=== MODULE 1 FINISHED SUCCESSFULLY ===")
    except Exception as e:
        print(f"[-] Module 1 Failed: {str(e)}")

def trigger_module_2():
    """Runs Module 2: Standard Retrieval-Augmented Generation (RAG)"""
    try:
        from src.generator import ComplianceGenerator
        print("\n=== STARTING MODULE 2: GENERATION & ORCHESTRATION ENGINE ===")
        
        generator = ComplianceGenerator()
        print("\n[+] Standard RAG Pipeline Active.")
        user_query = input("Ask an audit question targeting the PDF: ")
        
        if not user_query.strip():
            print("[-] Query aborted: empty string provided.")
            return

        result = generator.generate_response(user_query)
        
        print("\n" + "="*60)
        print("STANDARD RAG RESPONSE:")
        print("="*60)
        print(result["answer"])
        print("="*60)
        print(f"\n[+] Verified against {len(result['source_documents'])} text sections.")
        print("=== MODULE 2 FINISHED SUCCESSFULLY ===")
    except Exception as e:
        print(f"[-] Module 2 Failed: {str(e)}")
        print("[-] Ensure Ollama is running and your 'config/llm_config.yaml' has the 'llm' block.")

def trigger_module_3():
    """Runs Module 3: Advanced Agentic LangGraph Pipeline"""
    try:
        from src.agent import ComplianceAgentRouter
        print("\n=== STARTING MODULE 3: ADVANCED AGENTIC LANGGRAPH PIPELINE ===")
        
        agent_core = ComplianceAgentRouter()
        graph = agent_core.build_workflow_graph()
        
        print("\n[+] LangGraph State Machine Active.")
        print("Routing Profiles Ready: [vector_store], [math_engine], [general_chat]")
        user_query = input("Ask the Agent: ")
        
        if not user_query.strip():
            print("[-] Query aborted: empty string provided.")
            return

        initial_state = {"question": user_query, "route": "", "context": "", "response": ""}
        output_state = graph.invoke(initial_state)
        
        print("\n" + "="*60)
        print("AGENT STATE WORKFLOW COMPLETE RESPONSE:")
        print("="*60)
        print(output_state["response"])
        print("="*60)
        print("=== MODULE 3 FINISHED SUCCESSFULLY ===")
    except Exception as e:
        print(f"[-] Module 3 Failed: {str(e)}")

def trigger_module_4():
    """Runs Module 4: Rigorous LLMOps Evaluation Gate"""
    try:
        from src.evaluation import LLMPerformanceEvaluator
        print("\n=== STARTING MODULE 4: AUTOMATED LLMOPS EVALUATION GATE ===")
        
        evaluator = LLMPerformanceEvaluator()
        metrics = evaluator.execute_evaluation_suite()
        
        print("\n" + "="*60)
        print("PRODUCTION METRICS REPORT:")
        print("="*60)
        for metric_name, score in metrics.items():
            print(f" {metric_name.upper()}: {score:.4f}")
        print("="*60)
        
        # Quality deployment gate condition
        if metrics.get("faithfulness", 0) >= 0.7:
            print("[+] PASS: System satisfies enterprise safety parameters.")
        else:
            print("[-] FAIL: Hallucination risks flagged below standard thresholds.")
        print("=== MODULE 4 FINISHED SUCCESSFULLY ===")
    except Exception as e:
        print(f"[-] Module 4 Failed: {str(e)}")

def main():
    while True:
        clear_screen()
        print("=========================================================")
        print("         ENTERPRISE FINANCIAL LLM AUDITOR PLATFORM       ")
        print("=========================================================")
        print("[1] Run Module 1: Ingest PDF & Build Local Vector DB")
        print("[2] Run Module 2: Standard RAG (Direct Document Query)")
        print("[3] Run Module 3: Advanced RAG (LangGraph Intent Routing Agent)")
        print("[4] Run Module 4: Automated LLMOps Evaluation (Ragas Suite)")
        print("[5] Exit Architecture Pipeline")
        print("=========================================================")
        
        choice = input("Select processing stage [1-5]: ").strip()
        
        if choice == "1":
            trigger_module_1()
        elif choice == "2":
            trigger_module_2()
        elif choice == "3":
            trigger_module_3()
        elif choice == "4":
            trigger_module_4()
        elif choice == "5":
            print("\n[+] Exiting pipeline interface cleanly. Project complete.")
            sys.exit(0)
        else:
            print("[-] Invalid input selection. Choose between options 1 to 5.")
            
        input("\nPress Enter to return to main pipeline menu...")

if __name__ == "__main__":
    main()