import os
import torch
from unsloth import FastLanguageModel

def create_dummy_lora(model_name="Qwen/Qwen2.5-0.5B-Instruct", output_dir="outputs/dummy_lora"):
    print(f"Loading '{model_name}' to create a dummy LoRA...")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
    )

    print("Injecting fast rank-8 LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0, 
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving dummy LoRA tensors to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done! Dummy LoRA adapter is ready for vLLM testing.")

if __name__ == "__main__":
    create_dummy_lora()
