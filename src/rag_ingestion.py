import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
REPO_PATH = "./src"  # The directory to embed
INDEX_PATH = "./outputs/vector_store/antigravity_index.faiss"
METADATA_PATH = "./outputs/vector_store/antigravity_metadata.json"

# Load the local, open-source embedding model
print("Loading Embedding Model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
EMBEDDING_DIM = embedder.get_sentence_embedding_dimension()

# ==============================================================================
# 2. THE CHUNKER (Syntax-Aware Splitter)
# ==============================================================================
def chunk_file(file_path: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Reads a file and splits it into overlapping text chunks.
    For a production IDE, you would use an AST parser here to chunk by 
    classes/functions, but character-chunking works for the MVP.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    chunks = []
    # Avoid infinite loop or errors on very small files
    if len(text) <= chunk_size:
        return [{"source": file_path, "content": text}]
        
    step = chunk_size - overlap
    if step <= 0:
        step = chunk_size # fallback
        
    for i in range(0, len(text), step):
        chunk_text = text[i:i + chunk_size]
        chunks.append({
            "source": file_path,
            "content": chunk_text
        })
    return chunks

# ==============================================================================
# 3. THE INGESTION PIPELINE
# ==============================================================================
def build_vector_database():
    all_chunks = []
    
    # 1. Traverse the repository
    print(f"Scanning repository: {REPO_PATH}")
    for root, _, files in os.walk(REPO_PATH):
        for file in files:
            if file.endswith(('.py', '.md', '.json')): # Target filetypes
                file_path = os.path.join(root, file)
                extracted = chunk_file(file_path)
                all_chunks.extend(extracted)
                
    print(f"Total chunks extracted: {len(all_chunks)}")
    if not all_chunks:
        print("No chunks found. Exiting.")
        return
        
    # 2. Generate Embeddings (The Holographic Conversion)
    print("Converting text chunks to geometric vectors...")
    texts_to_embed = [chunk["content"] for chunk in all_chunks]
    embeddings = embedder.encode(texts_to_embed, convert_to_numpy=True)
    
    # 3. Build the FAISS Index
    print("Building FAISS index...")
    # Using L2 distance (Euclidean) for similarity search
    index = faiss.IndexFlatL2(EMBEDDING_DIM) 
    index.add(embeddings)
    
    # 4. Save to Disk
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    
    # Save the metadata (so we know which chunk corresponds to which vector)
    with open(METADATA_PATH, 'w') as f:
        json.dump(all_chunks, f)
        
    print(f"SUCCESS: Vector database locked and saved to {INDEX_PATH}")

if __name__ == "__main__":
    build_vector_database()
