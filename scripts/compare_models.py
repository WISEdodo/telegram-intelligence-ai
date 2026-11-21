"""
scripts/compare_models.py
-------------------------
Day 11: Head-to-Head Benchmark: Base Model vs. Fine-Tuned LoRA Model.
Evaluates both on data/processed/test.jsonl and produces a comparison table.
"""

import json
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "adapters/v1"
TEST_DATA_PATH = Path("data/processed/test.jsonl")

# 1. Load Tokenizer & Base Model in 4-bit
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading Base Model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    dtype=torch.bfloat16,
    device_map="auto"
)

# 2. Load Test Data
test_samples = []
with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            test_samples.append(json.loads(line))

print(f"Loaded {len(test_samples)} test samples.\n")

def run_inference(model, text: str) -> str:
    prompt = (
        f"<|im_start|>user\n"
        f"Analyze this Telegram message. Rate its importance (1-5) and write a factual summary:\n"
        f"- Preserve key factual details: names, dates, numbers, locations, roles, and episode info.\n"
        f"- Preserve uncertainty (reportedly, allegedly, in talks, expected, confirmed); never state unconfirmed claims as fact.\n"
        f"- Do not omit key details merely for brevity.\n\n"
        f"Message:\n{text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def evaluate_model(model, name: str):
    print(f"\nEvaluating: {name}...")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl, errors = [], [], [], []
    pred_summaries, ref_summaries, raw_outputs = [], [], []

    for sample in test_samples:
        output = run_inference(model, sample["text"])
        raw_outputs.append(output)
        ref_summary = sample["summary"]
        ref_imp = int(sample["importance"])

        # Parse Importance first
        imp_match = re.search(
            r"(?:Importance:\s*|Rating:\s*)([1-5])",
            output, 
            re.IGNORECASE
        )
        pred_imp = int(imp_match.group(1)) if imp_match else 2

        # Parse Summary
        sum_match = re.search(r"Summary:\s*(.*)", output, re.DOTALL)
        pred_summary = sum_match.group(1).strip() if sum_match else output

        scores = scorer.score(ref_summary, pred_summary)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)
        errors.append(abs(ref_imp - pred_imp))

        pred_summaries.append(pred_summary)
        ref_summaries.append(ref_summary)

    _, _, F1 = bert_score(pred_summaries, ref_summaries, lang="en", verbose=False)

    return {
        "rouge1": sum(r1) / len(r1),
        "rouge2": sum(r2) / len(r2),
        "rougeL": sum(rl) / len(rl),
        "bert_f1": F1.mean().item(),
        "mae": sum(errors) / len(errors),
        "sample_outputs": raw_outputs
    }

# --- EVALUATE BASE MODEL ---
base_results = evaluate_model(base_model, "Base Model (Zero-Shot)")

# --- ATTACH LORA & EVALUATE FINE-TUNED ---
print("\nAttaching LoRA Adapter...")
ft_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
ft_model.eval()

ft_results = evaluate_model(ft_model, "Fine-Tuned (LoRA)")

# --- PRINT COMPARISON TABLE ---
print("\n" + "="*70)
print(f"{'METRIC':<20} | {'BASE MODEL':<15} | {'FINE-TUNED':<15} | {'DELTA':<10}")
print("="*70)
for m, label in [("rouge1", "ROUGE-1 F1"), ("rouge2", "ROUGE-2 F1"), ("rougeL", "ROUGE-L F1"), ("bert_f1", "BERTScore F1"), ("mae", "Importance MAE")]:
    b_val = base_results[m]
    f_val = ft_results[m]
    delta = f_val - b_val
    sign = "+" if delta > 0 else ""
    # For MAE, lower is better, so negative delta is green
    print(f"{label:<20} | {b_val:<15.4f} | {f_val:<15.4f} | {sign}{delta:.4f}")
print("="*70)

# --- SHOW SAMPLE COMPARISONS ---
print("\n" + "="*70)
print("SIDE-BY-SIDE QUALITATIVE COMPARISONS")
print("="*70)

for i in range(len(test_samples)):
    sample = test_samples[i]
    print(f"\n--- [TEST SAMPLE #{i+1}] ---")
    print(f"Message:      {sample['text'].strip()[:100]}...")
    print(f"Ground Truth: {sample['summary']}")
    print(f"Target Score: {sample['importance']}")
    print(f"\n[Base Model (Raw)]:\n{base_results['sample_outputs'][i]}")
    print(f"\n[Fine-Tuned (LoRA)]:\n{ft_results['sample_outputs'][i]}")
    print("-" * 70)