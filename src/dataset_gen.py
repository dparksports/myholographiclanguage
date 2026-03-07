import json
from datasets import load_dataset
from encoder import HolographicEncoder
from tqdm import tqdm

def main():
    print("Loading dataset snippet for generation...")
    # Using AG News as a sample source of diverse factual statements
    ds = load_dataset('ag_news', split='train[:5000]')
    texts = ds['text']
    
    encoder = HolographicEncoder()
    print("Encoding texts to Holo-Tokens...")
    
    # Process in batches
    batch_size = 128
    dataset_records = []
    
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        holo_tokens = encoder.encode_text_to_tokens(batch_texts)
        
        for text, token in zip(batch_texts, holo_tokens):
            record = {
                "instruction": f"Decode the following holographic concept: {token}",
                "input": "",
                "output": text
            }
            dataset_records.append(record)
            
    with open("../data/holo_dataset.json", "w") as f:
        json.dump(dataset_records, f, indent=2)
        
    print(f"Saved {len(dataset_records)} examples to ../data/holo_dataset.json")

if __name__ == "__main__":
    main()
