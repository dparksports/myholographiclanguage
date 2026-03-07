import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
import os
import argparse
from tqdm import tqdm

class VQLayer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VQLayer, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, inputs):
        # inputs shape: (batch_size, embedding_dim)
        distances = (torch.sum(inputs**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(inputs, self.embedding.weight.t()))

        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # Quantize
        quantized = torch.matmul(encodings, self.embedding.weight)

        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()

        return quantized, loss, encoding_indices.squeeze(1)

class VQVAE(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=128, num_embeddings=8192, commitment_cost=0.25):
        super(VQVAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
        self.vq = VQLayer(num_embeddings, hidden_dim, commitment_cost)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        quantized, vq_loss, indices = self.vq(z)
        x_recon = self.decoder(quantized)
        return x_recon, vq_loss, indices

    def get_indices(self, x):
        z = self.encoder(x)
        _, _, indices = self.vq(z)
        return indices

def train_vq_vae(model, dataloader, epochs, device, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon = 0
        total_vq = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            x = batch[0].to(device)
            optimizer.zero_grad()
            
            x_recon, vq_loss, _ = model(x)
            recon_loss = F.mse_loss(x_recon, x)
            
            loss = recon_loss + vq_loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_vq += vq_loss.item()
            
            pbar.set_postfix({'loss': loss.item(), 'recon': recon_loss.item()})
            
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(dataloader):.4f} | Recon: {total_recon/len(dataloader):.4f} | VQ: {total_vq/len(dataloader):.4f}")

def main():
    parser = argparse.ArgumentParser(description="Train VQ-VAE on sentence embeddings")
    parser.add_argument("--samples", type=int, default=50000, help="Number of samples to generate embeddings for")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--vocab_size", type=int, default=8192, help="Number of codebook vectors")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load a generic dataset (e.g., wikipedia or wikitext)
    print("Loading dataset...")
    # fallback to ag_news if wikipedia is too large to download quickly for prototype
    ds = load_dataset('ag_news', split='train')
    texts = ds['text'][:args.samples]

    # 2. Get embeddings using sentence-transformers
    print("Generating embeddings...")
    st_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    embeddings = st_model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_tensor=True)
    
    # 3. Create DataLoader
    dataset = TensorDataset(embeddings)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # 4. Initialize and train VQ-VAE
    print(f"Training VQ-VAE with vocab_size={args.vocab_size}...")
    vq_vae = VQVAE(input_dim=384, hidden_dim=128, num_embeddings=args.vocab_size)
    train_vq_vae(vq_vae, dataloader, args.epochs, device)

    # 5. Save the trained model
    os.makedirs("../data", exist_ok=True)
    save_path = "../data/vq_vae_model.pth"
    torch.save(vq_vae.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    main()
