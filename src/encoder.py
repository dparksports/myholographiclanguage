import torch
import os
from sentence_transformers import SentenceTransformer
from build_vq_vae import VQVAE

class HolographicEncoder:
    def __init__(self, vq_model_path="../data/vq_vae_model.pth", vocab_size=8192, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.st_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        self.vq_vae = VQVAE(input_dim=384, hidden_dim=128, num_embeddings=vocab_size)
        
        # Load weights
        if os.path.exists(vq_model_path):
            self.vq_vae.load_state_dict(torch.load(vq_model_path, map_location=self.device))
            self.vq_vae.to(self.device)
            self.vq_vae.eval()
        else:
            print(f"Warning: {vq_model_path} not found. Please train VQ-VAE first.")
            
    def encode_text_to_tokens(self, text_list):
        embeddings = self.st_model.encode(text_list, convert_to_tensor=True, device=self.device)
        with torch.no_grad():
            _, _, indices = self.vq_vae(embeddings)
        # Format as Holographic symbols
        holo_tokens = [f"<|HOLO-{idx.item()}|>" for idx in indices]
        return holo_tokens

if __name__ == "__main__":
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A holographic language encodes high-dimensional vectors as discrete symbols."
    ]
    encoder = HolographicEncoder()
    print(encoder.encode_text_to_tokens(test_texts))
