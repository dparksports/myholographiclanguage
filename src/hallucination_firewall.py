from typing import List

class HallucinationFirewallTripped(Exception):
    def __init__(self, query: str, message: str = "Missing ground truth in repository."):
        self.query = query
        self.message = f"FIREWALL TRIPPED: '{query}' -> {message}"
        super().__init__(self.message)

class HallucinationFirewall:
    def __init__(self):
        print("[HallucinationFirewall] LLM-as-a-judge Firewall activated.")
        
    def validate_rag_query(self, query: str, retrieved_chunks: List[str]):
        """
        Validates that the required ground truth exists in the retrieved context.
        Mock implementation: raises exception only if chunks are empty.
        """
        if not retrieved_chunks:
            raise HallucinationFirewallTripped(query, "No context chunks retrieved.")
        
        # Simulating LLM verifying the ground truth in context
        pass
