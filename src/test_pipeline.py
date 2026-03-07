import json
from holographic_pipeline import (
    OrchestratorInterceptPayload, 
    ExecutionStep, 
    ContextRequirements, 
    compile_execution_package
)
from vector_engine import VectorEngine
from hallucination_firewall import HallucinationFirewall

def test_pipeline():
    print("--- ANTIGRAVITY IDE PIPELINE TEST ---")
    
    vector_engine = VectorEngine()
    firewall = HallucinationFirewall()

    payload = OrchestratorInterceptPayload(
        task_id="test-task-1234",
        primary_intent="Implement Context Assembler testing.",
        execution_sequence=[
            ExecutionStep(step_id=1, target_lora_id="lora-python-algo-v1", description="Implement core logic.")
        ],
        context_requirements=ContextRequirements(
            rag_queries=["ContextAssembler implementation details", "Token budget logic"],
            hard_files=["src/holographic_pipeline.py"],
            soft_prompts=["corp-guide-01"]
        )
    )
    
    print("Compiling Generation Execution Package...")
    package = compile_execution_package(
        orchestrator_intent=payload,
        active_step=payload.execution_sequence[0],
        vector_engine=vector_engine,
        firewall=firewall
    )
    
    if package:
        print("\n[SUCCESS] Generated Package:")
        print(json.dumps(package.model_dump(), indent=2))
    else:
        print("\n[FAILURE] Package compilation failed.")
        
if __name__ == "__main__":
    test_pipeline()
