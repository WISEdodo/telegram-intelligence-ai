from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
import torch

def format_prompts(batch):
    formatted = []
    for text, summary, importance in zip(batch["text"], batch["summary"], batch["importance"]):
        prompt = (
            f"<|im_start|>user\n"
            f"Analyze this Telegram message. Rate its importance (1-5) and write a factual summary:\n"
            f"- Preserve key factual details: names, dates, numbers, locations, roles, and episode info.\n"
            f"- Preserve uncertainty (reportedly, allegedly, in talks, expected, confirmed); never state unconfirmed claims as fact.\n"
            f"- Do not omit key details merely for brevity.\n\n"
            f"Message:\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"Importance: {importance}\n"
            f"Summary: {summary}<|im_end|>"
        )
        formatted.append(prompt)
    return {"text": formatted}

# 4-Bit Quantization Config (BitsAndBytesConfig)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,  # <--- Change to bfloat16
    bnb_4bit_use_double_quant=True,
)

# Load Model & Tokenizer
model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # 1.5B is great and fast on 4GB VRAM
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,             # <--- Add this line
    device_map="auto"
)

# Configure LoRA (LoraConfig)
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=16,                           # rank
    lora_alpha=32,                  # scaling factor (usually 2 * r)
    target_modules=["q_proj", "v_proj"], # attention layers to adapt
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Look at how small trainable % is!


# SFTConfig & SFTTrainer (Test Run on 5 samples)
dataset = load_dataset("json", data_files={
    "train": "data/processed/train.jsonl",
    "validation": "data/processed/val.jsonl"
})
dataset = dataset.map(format_prompts, batched=True)
training_args = SFTConfig(
    output_dir="adapters/v1",
    num_train_epochs=4,               # 4 full passes over the data
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=2,                  # log loss every 2 steps
    
    eval_strategy="epoch",            # run validation at the end of each epoch
    save_strategy="epoch",            # save a checkpoint at each epoch
    load_best_model_at_end=True,      # keep the checkpoint with the lowest val loss
    
    fp16=False,
    bf16=True,
    
    dataset_text_field="text",
    max_length=512,
    report_to="none",                 # prevents wandb prompt
)
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],   # <--- pass validation set
    processing_class=tokenizer,
    args=training_args,
)

print("\n🚀 Starting training...")
trainer.train()

# Save final LoRA adapter weights and tokenizer
print("\n💾 Saving final LoRA adapter to adapters/v1 ...")
trainer.save_model("adapters/v1")
tokenizer.save_pretrained("adapters/v1")
print("[SUCCESS] Day 9 complete! Adapter saved in adapters/v1/")