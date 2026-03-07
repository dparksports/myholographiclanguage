from unsloth import FastLanguageModel
from encoder import HolographicEncoder
from transformers import AutoTokenizer
from peft import PeftModel
import torch
import warnings

warnings.filterwarnings('ignore')

def main():
    max_seq_length = 2048
    dtype = None 
    load_in_4bit = True

    model_name = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
    lora_path = "../data/lora_model"
    print(f"Loading Base LLM from {model_name} and LoRA from {lora_path}...")
    
    model, _ = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(lora_path)
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, lora_path)
    FastLanguageModel.for_inference(model)

    print("Loading VQ-VAE Encoder...")
    encoder = HolographicEncoder()

    prompt_template = """<|im_start|>system
You are a Holographic Decoder. Your job is to translate high-dimensional discrete symbols back into natural language concepts.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""
    
    test_concepts = [
        "Water is a transparent chemical substance.",
        "The quick brown fox jumps over the lazy dog."
    ]
    
    for concept in test_concepts:
        holo_tokens = encoder.encode_text_to_tokens([concept])
        token = holo_tokens[0]
        print(f"\n[Input Concept] -> {concept}")
        print(f"[Compression] -> Holographic Symbol: {token}")
        
        instruction = f"Decode the following holographic concept: {token}"
        prompt = prompt_template.format(instruction=instruction)
        
        inputs = tokenizer([prompt], return_tensors = "pt").to("cuda")
        
        print(f"[LLM Inference] Decoding {token} back to natural language...\n")
        outputs = model.generate(**inputs, max_new_tokens = 128, use_cache = True)
        
        response = tokenizer.batch_decode(outputs)[0]
        try:
            response = response.split("<|im_start|>assistant\n")[1].split("<|im_end|>")[0].strip()
        except:
            response = response.strip()
            
        print(f"Decoded Output: {response}")

if __name__ == "__main__":
    main()
