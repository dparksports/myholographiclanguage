from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

def main():
    max_seq_length = 2048
    dtype = None 
    load_in_4bit = True

    # 1. Load Model
    model_name = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
    print(f"Loading {model_name}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    # 2. Add custom tokens to tokenizer
    print("Adding Holo-Tokens to tokenizer...")
    holo_tokens = [f"<|HOLO-{i}|>" for i in range(8192)]
    tokenizer.add_tokens(holo_tokens)
    model.resize_token_embeddings(len(tokenizer))

    # 3. Apply PEFT / LoRA wrappers
    # Crucial: embed_tokens and lm_head MUST be targeted because we added new tokens!
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],
        lora_alpha = 16,
        lora_dropout = 0, 
        bias = "none",    
        use_gradient_checkpointing = "unsloth", 
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    # 4. Load dataset
    print("Loading generated dataset...")
    dataset = load_dataset("json", data_files={"train": "../data/holo_dataset.json"})['train']

    prompt_template = """<|im_start|>system
You are a Holographic Decoder. Your job is to translate high-dimensional discrete symbols back into natural language concepts.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""

    def formatting_prompts_func(examples):
        instructions = examples["instruction"]
        outputs      = examples["output"]
        texts = []
        for instruction, output in zip(instructions, outputs):
            text = prompt_template.format(instruction=instruction, output=output)
            texts.append(text)
        return { "text" : texts, }

    dataset = dataset.map(formatting_prompts_func, batched = True)

    # 5. Training
    print("Starting LoRA training...")
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False,
        args = TrainingArguments(
            per_device_train_batch_size = 1,
            gradient_accumulation_steps = 8,
            warmup_steps = 5,
            max_steps = 60,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
            report_to="none" # disable wandb for prototype
        ),
    )

    trainer.train()

    # 6. Save model
    print("Saving the LoRA model...")
    model.save_pretrained("../data/lora_model")
    tokenizer.save_pretrained("../data/lora_model")

if __name__ == "__main__":
    main()
