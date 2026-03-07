import uuid
import json
import xml.etree.ElementTree as ET
import xml.dom.minidom
from typing import List, Optional
from pydantic import BaseModel, Field, ValidationError

class ExecutionStep(BaseModel):
    step_id: int = Field(..., description="Sequential order of execution.")
    target_lora_id: str = Field(..., description="The highly specialized LoRA adapter to hot-swap.")
    description: Optional[str] = Field(None, description="Human-readable description of the step's goal.")

class ContextRequirements(BaseModel):
    rag_queries: List[str] = Field(default_factory=list, description="Semantic queries.")
    hard_files: List[str] = Field(default_factory=list, description="Exact file paths.")
    soft_prompts: List[str] = Field(default_factory=list, description="Corporate guidelines.")

class OrchestratorInterceptPayload(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique UUID.")
    primary_intent: str = Field(..., description="The high-level goal parsed from the user.")
    execution_sequence: List[ExecutionStep] = Field(..., description="The ordered steps of LoRA injections.")
    context_requirements: ContextRequirements = Field(..., description="Physical variables required.")

class GenerationExecutionPackage(BaseModel):
    task_id: str
    target_base_model: str
    active_lora_injection: Optional[str] = None
    compiled_system_prompt: str
    injected_context_xml: str
    developer_instruction: str

from vector_engine import VectorEngine
from hallucination_firewall import HallucinationFirewall, HallucinationFirewallTripped

# ==============================================================================
# 1. THE RAG RESOLUTION PIPELINE
# ==============================================================================
def resolve_rag_queries(
    rag_queries: List[str], 
    vector_engine, 
    firewall
) -> List[str]:
    """
    Takes the Orchestrator's requested queries, fetches the vectors, 
    and forces them through the LLM-as-a-judge firewall.
    """
    validated_context = []
    
    for query in rag_queries:
        print(f"[RAG ROUTER] Firing semantic query: '{query}'")
        
        # 1. Fetch from local FAISS
        # Assuming your vector_engine returns a list of text chunks
        retrieved_chunks = vector_engine.search(query, top_k=3) 
        
        if not retrieved_chunks:
            raise Exception(f"CRITICAL: Vector Engine returned 0 results for '{query}'")
            
        # 2. Slam it into the Firewall
        # This will raise HallucinationFirewallTripped if the facts are missing
        firewall.validate_rag_query(query, retrieved_chunks)
        print(f"[FIREWALL] CLEAR: Validated ground truth for '{query}'")
        
        validated_context.extend(retrieved_chunks)
        
    return validated_context

class TokenBudgetEstimator:
    @staticmethod
    def estimate_tokens(text: str) -> int:
        return len(text) // 4

class MockFileSystemReader:
    def read(self, path: str) -> str:
        return f"# [MOCK CONTENT FOR FILE: {path}]\ndef mock_function(): pass\n"

class MockSoftPromptLoader:
    def load(self, prompt_id: str) -> str:
        return f"// [MOCK CORPORATE GUIDELINE: {prompt_id}]\nStrictly adhere to standards.\n"

class ContextAssembler:
    def __init__(self, max_context_tokens: int = 8192):
        self.max_tokens = max_context_tokens
        self.file_system_reader = MockFileSystemReader()
        self.soft_prompt_loader = MockSoftPromptLoader()

    def _truncate_to_budget(self, text: str, remaining_budget: int) -> str:
        char_limit = remaining_budget * 4
        if len(text) > char_limit:
            return text[:char_limit] + "\n...[TRUNCATED BY CONTEXT ASSEMBLER]..."
        return text

    def build_xml_payload(self, validated_rag_chunks: List[str], hard_files: List[str], soft_prompts: List[str]) -> str:
        root = ET.Element("injected_context")
        current_tokens = 0

        for prompt_id in soft_prompts:
            content = self.soft_prompt_loader.load(prompt_id)
            budget = self.max_tokens - current_tokens
            if budget <= 0: break
            safe_content = self._truncate_to_budget(content, budget)
            elem = ET.SubElement(root, "soft_prompt", source=prompt_id)
            elem.text = safe_content
            current_tokens += TokenBudgetEstimator.estimate_tokens(safe_content)

        for file_path in hard_files:
            content = self.file_system_reader.read(file_path)
            budget = self.max_tokens - current_tokens
            if budget <= 0: break
            safe_content = self._truncate_to_budget(content, budget)
            elem = ET.SubElement(root, "hard_file", source=file_path)
            elem.text = safe_content
            current_tokens += TokenBudgetEstimator.estimate_tokens(safe_content)

        for idx, chunk in enumerate(validated_rag_chunks):
            budget = self.max_tokens - current_tokens
            if budget <= 0: break
            safe_content = self._truncate_to_budget(chunk, budget)
            elem = ET.SubElement(root, "rag_snippet", source=f"vector_engine_result_{idx}")
            elem.text = safe_content
            current_tokens += TokenBudgetEstimator.estimate_tokens(safe_content)

        raw_xml = ET.tostring(root, encoding='unicode')
        dom = xml.dom.minidom.parseString(raw_xml)
        return dom.toprettyxml(indent="  ")

# ==============================================================================
# 2. THE MASTER COMPILER (Updated)
# ==============================================================================
def compile_execution_package(
    orchestrator_intent: OrchestratorInterceptPayload, 
    active_step: ExecutionStep,
    vector_engine: VectorEngine,
    firewall: HallucinationFirewall,
    max_tokens: int = 8192
) -> GenerationExecutionPackage:
    print(f"\n--- INITIATING HOLOGRAPHIC COMPILATION: TASK {orchestrator_intent.task_id} ---")
    
    # STEP 1: Resolve and Validate Semantic Knowledge
    try:
        validated_rag_chunks = resolve_rag_queries(
            rag_queries=orchestrator_intent.context_requirements.rag_queries,
            vector_engine=vector_engine,
            firewall=firewall
        )
    except Exception as e:
        print(f"\n[PIPELINE ABORTED] {str(e)}")
        # Fail gracefully, bouncing the request back to the human developer
        return None 

    # STEP 2: Assemble the Physical Token Payload
    print("[ASSEMBLER] Binding validated facts into XML boundaries...")
    assembler = ContextAssembler(max_context_tokens=max_tokens)
    injected_xml = assembler.build_xml_payload(
        validated_rag_chunks=validated_rag_chunks,
        hard_files=orchestrator_intent.context_requirements.hard_files,
        soft_prompts=orchestrator_intent.context_requirements.soft_prompts
    )
    
    # STEP 3: Materialize the Final Pydantic Contract
    print("[ASSEMBLER] Locking Execution Package parameters...")
    try:
        package = GenerationExecutionPackage(
            task_id=orchestrator_intent.task_id,
            target_base_model="meta-llama/Llama-3-70B-Instruct",
            active_lora_injection=active_step.target_lora_id,
            compiled_system_prompt=f"You are operating under the {active_step.target_lora_id} framework. Obey spatial boundaries strictly.",
            injected_context_xml=injected_xml,
            developer_instruction=orchestrator_intent.primary_intent
        )
        print(f"--- COMPILATION SUCCESSFUL: READY FOR VLLM INJECTION ---\n")
        return package
    except ValidationError as e:
        print(f"\n[PIPELINE ABORTED] Execution Package failed schema validation: {e}")
        return None
