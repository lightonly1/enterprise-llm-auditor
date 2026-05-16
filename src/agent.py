import yaml
from typing import Dict, TypedDict, Literal
from langgraph.graph import StateGraph, END
from src.generator import ComplianceGenerator

# 1. Define our Graph State structure
class AgentState(TypedDict):
    question: str
    route: str
    context: str
    response: str

class ComplianceAgentRouter:
    def __init__(self, config_path: str = "config/llm_config.yaml"):
        # We reuse your working Module 2 generator engine inside the agent node
        self.generator = ComplianceGenerator(config_path)
        
    def intent_router_node(self, state: AgentState) -> Dict:
        """Evaluates the incoming text query and assigns a target processing route."""
        q = state["question"].lower()
        print(f"[*] Agent Node: Analyzing routing intent for query...")
        
        # Simple deterministic intent routing rules (Can be extended with LLM choices)
        if any(word in q for word in ["risk", "compliance", "audit", "finding", "according to", "pdf", "document"]):
            chosen_route = "vector_store"
        elif any(word in q for word in ["calculate", "sum", "math", "total", "multiply", "add"]):
            chosen_route = "math_engine"
        else:
            chosen_route = "general_chat"
            
        print(f"[+] Agent Node: Routing query via path -> [{chosen_route}]")
        return {"route": chosen_route}

    def execute_rag_node(self, state: AgentState) -> Dict:
        """Executes the standard RAG pipeline built in Module 2."""
        print("[*] Route Node: Executing Vector Store Retrieval & Document Processing...")
        result = self.generator.generate_response(state["question"])
        return {"response": result["answer"]}

    def execute_math_node(self, state: AgentState) -> Dict:
        """Routes execution to a defensive processing block for calculation safety."""
        print("[*] Route Node: Executing Local Python Math Evaluator Core...")
        # Mock calculation verification system for compliance numbers
        calculation_fallback = (
            "⚠️ [MATH ENGINE RESPONSE] To maintain audit precision, mathematical columns, ledger sums, "
            "and balance checks require structural spreadsheet parsers. LLM calculation estimation disabled."
        )
        return {"response": calculation_fallback}

    def execute_general_node(self, state: AgentState) -> Dict:
        """Direct conversational interface skipping deep retrieval passes."""
        print("[*] Route Node: Executing Direct Conversational Fallback Processing...")
        raw_response = self.generator.llm.invoke(state["question"])
        return {"response": raw_response.strip()}

    def build_workflow_graph(self):
        """Constructs the directional state graph topology."""
        workflow = StateGraph(AgentState)
        
        # Register processing nodes
        workflow.add_node("router", self.intent_router_node)
        workflow.add_node("rag_processor", self.execute_rag_node)
        workflow.add_node("math_processor", self.execute_math_node)
        workflow.add_node("general_processor", self.execute_general_node)
        
        # Set the entry gate
        workflow.set_entry_point("router")
        
        # Define conditional logic edges mapping from the router output state
        workflow.add_conditional_edges(
            "router",
            lambda state: state["route"],
            {
                "vector_store": "rag_processor",
                "math_engine": "math_processor",
                "general_chat": "general_processor"
            }
        )
        
        # Map the terminal ends
        workflow.add_edge("rag_processor", END)
        workflow.add_edge("math_processor", END)
        workflow.add_edge("general_processor", END)
        
        return workflow.compile()