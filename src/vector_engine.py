import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List

class VectorEngine:
    """
    Local Vector Engine powered by FAISS and Sentence Transformers.
    Instantiates the model and loads the inverted index from disk.
    """
    def __init__(
        self, 
        index_path: str = "outputs/vector_store/antigravity_index.faiss",
        metadata_path: str = "outputs/vector_store/antigravity_metadata.json",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        print(f"[VectorEngine] Booting up semantic router using {model_name}...")
        self.embedder = SentenceTransformer(model_name)
        
        self.index_path = index_path
        self.metadata_path = metadata_path
        
        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Vector Database not found at {index_path}. Did you run rag_ingestion.py?")
            
        print(f"[VectorEngine] Loading FAISS index from disk...")
        self.index = faiss.read_index(index_path)
        
        print(f"[VectorEngine] Loading geometric metadata map...")
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
            
        print("[VectorEngine] Vector router locked and active.")

    def search(self, query: str, top_k: int = 3) -> List[str]:
        """
        Converts a semantic query into a vector and retrieves the closest chunks 
        from the local FAISS index.
        """
        # Embed the query
        query_vector = self.embedder.encode([query], convert_to_numpy=True)
        
        # Search the inverted index
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for rank, idx in enumerate(indices[0]):
            if idx == -1: 
                continue # FAISS returns -1 if there aren't enough vectors
            chunk_data = self.metadata[idx]
            
            # Format the output for the ContextAssembler
            results.append(
                f"<!-- SOURCE: {chunk_data['source']} Distance: {distances[0][rank]:.4f} -->\n"
                f"{chunk_data['content']}"
            )
            
        return results

if __name__ == "__main__":
    # Quick standalone test
    engine = VectorEngine()
    print("\n[TEST] Searching for: 'ContextAssembler'")
    results = engine.search("ContextAssembler")
    for i, res in enumerate(results):
        print(f"\n--- Result {i+1} ---\n{res}")
