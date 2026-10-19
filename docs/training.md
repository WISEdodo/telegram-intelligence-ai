# Training Guide — QLoRA Fine-Tuning

## Overview

This document covers the complete fine-tuning workflow: from raw labeled data to a saved LoRA adapter that can be loaded for inference.

---

## 1. Base Model Selection

### Recommended: Qwen2.5-3B-Instruct

| Property | Value |
|----------|-------|
| Parameters | 3B |
| Context Window | 32,768 tokens |
| License | Apache 2.0 |
| HF Hub | `Qwen/Qwen2.5-3B-Instruct` |
| VRAM (4-bit) | ~6–8 GB |

**Alternative:** `meta-llama/Llama-3.2-3B-Instruct`

Choose based on GPU availability and preference. Qwen2.5 is slightly stronger on multilingual content.

---

## 2. Dataset Format

All data lives in `data/labeled/`. Format: **JSONL** (one JSON object per line).

### Split Sizes (target)

| Split | Count | Strategy |
|-------|-------|----------|
| train | ~360 | Random sample from labeled data |
| val | ~80 | Same distribution, used for early stopping |
| test | ~80 | Held out — NEVER seen during training |

### Example Record

```json
{
  "id": "ch_techcrunch_msg_99182",
  "source": "@techcrunch_official",
  "timestamp": "2025-03-10T14:22:00Z",
  "text": "OpenAI today announced GPT-5 with a 2M token context window and native multimodal reasoning. Pricing starts at $0.002/1K tokens for the API.",
  "summary": "OpenAI released GPT-5 featuring a 2M-token context window and multimodal reasoning at $0.002/1K tokens via API.",
  "importance": 5,
  "topics": ["ai", "product-launch"],
  "action_items": ["Evaluate GPT-5 API costs", "Update model comparison table"]
}
```

### Prompt Template

The training script formats each example using this template:

```
<|im_start|>system
You are an expert analyst that reads Telegram channel messages and produces concise, accurate summaries. Rate each message's importance from 1 (trivial) to 5 (critical/breaking).
<|im_end|>
<|im_start|>user
Summarize the following Telegram message and rate its importance:

{text}
<|im_end|>
<|im_start|>assistant
Summary: {summary}
Importance: {importance}/5
<|im_end|>
```

---

## 3. LoRA Configuration

Defined in `configs/model.yaml`:

```yaml
base_model: "Qwen/Qwen2.5-3B-Instruct"
load_in_4bit: true
bnb_4bit_compute_dtype: "bfloat16"
bnb_4bit_quant_type: "nf4"
use_nested_quant: true

lora:
  r: 16
  lora_alpha: 32
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  lora_dropout: 0.05
  bias: "none"
  task_type: "CAUSAL_LM"
```

---

## 4. Training Configuration

Defined in `configs/training.yaml`:

```yaml
output_dir: "./adapters/v1"
num_train_epochs: 3
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 4   # effective batch = 16
learning_rate: 2e-4
lr_scheduler_type: "cosine"
warmup_ratio: 0.03
weight_decay: 0.001
max_seq_length: 512
logging_steps: 10
eval_strategy: "steps"
eval_steps: 50
save_strategy: "steps"
save_steps: 100
load_best_model_at_end: true
metric_for_best_model: "eval_loss"
fp16: false
bf16: true
optim: "paged_adamw_32bit"
report_to: "none"           # set to "wandb" to enable tracking
```

---

## 5. Running Training

### Step 1: Prepare the dataset

```bash
python -m src.training.prepare_dataset \
  --input data/labeled/ \
  --output data/hf_dataset/ \
  --test-size 0.1 \
  --val-size 0.1
```

### Step 2: Launch training

```bash
python -m src.training.train_sft \
  --model-config configs/model.yaml \
  --train-config configs/training.yaml \
  --dataset data/hf_dataset/
```

### Step 3 (optional): Multi-GPU training

```bash
torchrun --nproc_per_node=2 -m src.training.train_sft \
  --model-config configs/model.yaml \
  --train-config configs/training.yaml \
  --dataset data/hf_dataset/
```

---

## 6. Monitoring Training

### Loss Curve (expected)

| Epoch | Train Loss | Val Loss |
|-------|-----------|---------|
| 0.5 | ~2.1 | ~2.0 |
| 1.0 | ~1.6 | ~1.5 |
| 2.0 | ~1.2 | ~1.2 |
| 3.0 | ~1.0 | ~1.1 |

Watch for **val loss diverging from train loss** — that's the overfitting signal with only 400–600 examples.

### Enable W&B logging (optional)

```bash
pip install wandb
wandb login
# Set report_to: "wandb" in training.yaml
```

---

## 7. Adapter Output

After training, `adapters/v1/` will contain:

```
adapters/v1/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

### Loading the adapter for inference

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    load_in_4bit=True,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "adapters/v1/")
tokenizer = AutoTokenizer.from_pretrained("adapters/v1/")
```

---

## 8. Common Issues & Fixes

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| CUDA OOM | Batch size too large | Reduce `per_device_train_batch_size` to 2, increase `gradient_accumulation_steps` to 8 |
| Val loss diverges early | Too many epochs or high LR | Reduce epochs to 2 or LR to 1e-4 |
| Repetitive outputs | Max sequence length too short | Increase `max_seq_length` to 1024 |
| Slow tokenization | Dataset not pre-tokenized | Set `packing=True` in SFTTrainer |
| bitsandbytes not found | Missing CUDA dependency | `pip install bitsandbytes --upgrade` |

---

## 9. Uploading to Hugging Face Hub (optional)

```bash
huggingface-cli login
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM
# Load and push
model.push_to_hub('YOUR_USERNAME/telegram-intel-qwen2.5-3b-lora')
tokenizer.push_to_hub('YOUR_USERNAME/telegram-intel-qwen2.5-3b-lora')
"
```

---

## 10. Iteration Checklist

After your first training run, go through this list:

- [ ] Val loss is lower than base model perplexity — if not, check data quality
- [ ] Generated summaries are coherent and factual — spot-check 20 examples
- [ ] No catastrophic forgetting — model still follows basic instructions
- [ ] Latency is acceptable — benchmark with `src/training/evaluate.py --latency`
- [ ] Adapter size is reasonable — typically 20–80 MB for rank-16 adapters
