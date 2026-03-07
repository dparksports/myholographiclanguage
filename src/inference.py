from unsloth import FastLanguageModel
from encoder import HolographicEncoder
import torch
import warnings

warnings.filterwarnings('ignore')

def main():
    max_seq_length = 2048
    dtype = None 
    load_in_4bit = True

    model_name = "../data/lora_model" # Path to trained model
    print(f"Loading LLM from {model_name}...")
    
    try:
        model, _ = FastLanguageModel.from_pretrained(
            model_name = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
        )
        from transformers import AutoTokenizer
        from peft import PeftModel
        
        tokenizer = AutoTokenizer.from_pretrained("../data/lora_model")
        model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(model, "../data/lora_model")
        FastLanguageModel.for_inference(model)
    except Exception as e:
        print(f"Error loading LLM: {e}")
        print("Please run train.py first to train the LoRA.")
        return

    print("Loading VQ-VAE Encoder...")
    encoder = HolographicEncoder()

    prompt_template = """<|im_start|>system
You are a Holographic Decoder. Your job is to translate high-dimensional discrete symbols back into natural language concepts.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""
    
    while True:
        user_input = input("\nEnter a factual concept to convert to a Holo-Token (or 'quit'): ")
        if user_input.lower() in ['quit', 'q', 'exit']:
            break
            
        # 1. Compress into Holo-Token
        holo_tokens = encoder.encode_text_to_tokens([user_input])
        token = holo_tokens[0]
        print(f"\n[Compression] -> VQ-VAE Bottleneck -> Holographic Symbol: {token}")
        
        # 2. Ask the LLM to decode it
        instruction = f"Decode the following holographic concept: {token}"
        prompt = prompt_template.format(instruction=instruction)
        
        inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")
        
        print(f"[LLM Inference] Decoding {token} back to natural language...\n")
        outputs = model.generate(**inputs, max_new_tokens = 128, use_cache = True)
        
        response = tokenizer.batch_decode(outputs)[0]
        # Clean up output
        try:
            response = response.split("<|im_start|>assistant\n")[1].split("<|im_end|>")[0].strip()
        except:
            response = response.strip()
            
        print(f"Decoded Output: {response}")

if __name__ == "__main__":
    main()
