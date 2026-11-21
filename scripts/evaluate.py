"""
scripts/evaluate.py
-------------------
Day 10: Automated evaluation harness on locked test set.
Computes ROUGE-1, ROUGE-2, ROUGE-L and Importance MAE.
"""

import json
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score

# 1. Setup paths
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "adapters/v1"
TEST_DATA_PATH = Path("data/processed/test.jsonl")

# 2. Quantization & Model Loading
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading base model & tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print(f"Loading LoRA adapter from {ADAPTER_PATH}...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

# 3. Load Locked Test Data
test_samples = []
with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            test_samples.append(json.loads(line))

print(f"Loaded {len(test_samples)} test samples from {TEST_DATA_PATH}\n")

# 4. Helper function to generate prediction
def predict(text: str) -> str:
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
            temperature=0.1,        # low temp for deterministic eval
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Decode only the generated response
    gen_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return gen_text.strip()

# 5. Run Evaluation Loop
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
r1_scores, r2_scores, rl_scores, importance_errors = [], [], [], []
pred_summaries, ref_summaries = [], []  

print("="*60)
print("RUNNING INFERENCE ON TEST SAMPLES")
print("="*60)

for idx, sample in enumerate(test_samples):
    orig_text = sample["text"]
    ref_summary = sample["summary"]
    ref_importance = int(sample["importance"])
    
    output = predict(orig_text)
    
    # Parse Importance first
    imp_match = re.search(r"(?:Importance:\s*|Rating:\s*)([1-5])", output, re.IGNORECASE)
    pred_importance = int(imp_match.group(1)) if imp_match else 2

    # Parse Summary
    sum_match = re.search(r"Summary:\s*(.*)", output, re.DOTALL)
    pred_summary = sum_match.group(1).strip() if sum_match else output

    # Calculate metrics
    scores = scorer.score(ref_summary, pred_summary)
    r1_scores.append(scores["rouge1"].fmeasure)
    r2_scores.append(scores["rouge2"].fmeasure)
    rl_scores.append(scores["rougeL"].fmeasure)
    importance_errors.append(abs(ref_importance - pred_importance))
    pred_summaries.append(pred_summary)  
    ref_summaries.append(ref_summary)    

    # Print first 3 samples side-by-side
    if idx < 3:
        print(f"\n[Test Sample #{idx+1}]")
        print(f"  Input Text: {orig_text[:80]}...")
        print(f"  Ref Summary:  {ref_summary}")
        print(f"  Pred Summary: {pred_summary}")
        print(f"  Importance: Target={ref_importance} | Predicted={pred_importance}")
        print(f"  ROUGE-1: {scores['rouge1'].fmeasure:.2f}")
#
# Compute BERTScore (Semantic Similarity)
print("\nComputing BERTScore semantic similarity...")
P, R, F1 = bert_score(
    [s for s in pred_summaries],
    [s for s in ref_summaries],
    lang="en",
    verbose=False
)
bert_f1 = F1.mean().item()




# 6. Final Report
print("\n" + "="*60)
print("FINAL BENCHMARK RESULTS ON LOCKED TEST SET")
print("="*60)
print(f"ROUGE-1 F1:       {sum(r1_scores)/len(r1_scores):.4f}")
print(f"ROUGE-2 F1:       {sum(r2_scores)/len(r2_scores):.4f}")
print(f"ROUGE-L F1:       {sum(rl_scores)/len(rl_scores):.4f}")
print(f"BERTScore F1:     {bert_f1:.4f} (Semantic Meaning)") 
print(f"Importance MAE:   {sum(importance_errors)/len(importance_errors):.2f} (lower is better)")
print("="*60)