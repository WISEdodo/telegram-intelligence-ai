"""
src/models/inference.py
-----------------------
Production inference module for Telegram Intelligence AI.
Integrates Qwen2.5-1.5B-Instruct + LoRA adapter with:
1. Negative constraint steering in prompt (prevents role shifts and name expansion)
2. Token-overlap verification guardrail (detects ungrounded novel entities)
"""

import os
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Model and paths
BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER_PATH = str(PROJECT_ROOT / "adapters" / "v1")

SYSTEM_INSTRUCTION = (
    "Analyze this Telegram message. Rate its importance (1-5) and write a factual summary:\n"
    "- Preserve key factual details: names, dates, numbers, locations, roles, and episode info.\n"
    "- Preserve uncertainty (reportedly, allegedly, in talks, expected, confirmed); never state unconfirmed claims as fact.\n"
    "- Do not omit key details merely for brevity.\n"
    "- Negative Constraints: Do not expand partial names or invent surnames (e.g., if text mentions 'Carrie', do not write 'Carrie-Anne Moss'). "
    "Do not alter stated roles (never call a producer an actor or star). "
    "Do not extrapolate or introduce unstated entities, background lore, or facts not explicitly written in the message."
)

# Common words to exclude from capitalized entity checks (e.g. at sentence start)
STOPWORDS_SET = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "it", "its", "this", "that", "these", "those", "they", "their", "he", "she",
    "and", "or", "but", "not", "no", "if", "as", "about", "into", "after", "before",
    "summary", "importance", "official", "officially", "reportedly", "allegedly"
}


class TokenOverlapGuardrail:
    """
    Verifies factual grounding of generated summary against the source text.
    Flags novel capitalized entities and measures vocabulary overlap.
    """

    @staticmethod
    def _clean_tokens(text: str) -> List[str]:
        # Replace punctuation with space and split
        text_clean = re.sub(r"[^\w\s]", " ", text)
        return [t for t in text_clean.split() if t]

    @classmethod
    def find_novel_entities(cls, source_text: str, summary: str) -> List[str]:
        """
        Extracts capitalized words / potential named entities in summary
        that do not appear anywhere in source text (case-insensitive check).
        """
        source_lower = source_text.lower()
        summary_words = re.findall(r"\b[A-Z][a-zA-Z0-9'-]*\b", summary)
        
        novel = []
        for word in summary_words:
            w_lower = word.lower()
            if w_lower in STOPWORDS_SET:
                continue
            # If word is not found in source text
            if w_lower not in source_lower:
                novel.append(word)
        return list(dict.fromkeys(novel))  # preserve order, deduplicate

    @classmethod
    def compute_overlap(cls, source_text: str, summary: str) -> float:
        """
        Computes token overlap ratio: percentage of non-stopword tokens
        in summary that exist in the source message.
        """
        source_tokens = {t.lower() for t in cls._clean_tokens(source_text) if t.lower() not in STOPWORDS_SET}
        summary_tokens = [t.lower() for t in cls._clean_tokens(summary) if t.lower() not in STOPWORDS_SET]
        
        if not summary_tokens:
            return 1.0
        
        matching = sum(1 for t in summary_tokens if t in source_tokens)
        return round(matching / len(summary_tokens), 4)

    @classmethod
    def verify(cls, source_text: str, summary: str) -> Dict[str, Any]:
        novel = cls.find_novel_entities(source_text, summary)
        overlap = cls.compute_overlap(source_text, summary)
        passed = len(novel) == 0

        warning = None
        if not passed:
            warning = f"Ungrounded entities detected: {', '.join(novel)}"

        return {
            "passed": passed,
            "novel_entities": novel,
            "overlap_score": overlap,
            "warning": warning,
        }


class TelegramIntelModel:
    """
    Inference wrapper for the fine-tuned Telegram Intelligence model.
    """

    def __init__(
        self,
        base_model_id: str = BASE_MODEL_ID,
        adapter_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self.adapter_path = adapter_path or DEFAULT_ADAPTER_PATH

        print(f"[INFO] Initializing TelegramIntelModel...")
        print(f"[INFO] Base Model: {base_model_id}")
        print(f"[INFO] Adapter:    {self.adapter_path}")

        # 4-bit NF4 Quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config if self.device == "cuda" else None,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )

        if Path(self.adapter_path).exists():
            print(f"[INFO] Loading LoRA weights from {self.adapter_path}...")
            self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
        else:
            print(f"[WARN] Adapter path not found. Running base model zero-shot.")
            self.model = base_model

        self.model.eval()
        self.guardrail = TokenOverlapGuardrail()
        print("[INFO] Model loaded successfully.")

    def _build_prompt(self, text: str) -> str:
        return (
            f"<|im_start|>user\n"
            f"{SYSTEM_INSTRUCTION}\n\n"
            f"Message:\n{text.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _parse_output(self, raw_output: str) -> Dict[str, Any]:
        # Extract importance (1-5)
        imp_match = re.search(
            r"(?:Importance:\s*|Rating:\s*)([1-5])",
            raw_output,
            re.IGNORECASE,
        )
        importance = int(imp_match.group(1)) if imp_match else 2

        # Extract summary
        sum_match = re.search(r"Summary:\s*(.*)", raw_output, re.DOTALL | re.IGNORECASE)
        summary = sum_match.group(1).strip() if sum_match else raw_output.strip()

        # Clean trailing system markers if any
        summary = re.sub(r"<\|im_end\|>.*", "", summary).strip()

        return {
            "importance": importance,
            "summary": summary,
        }

    def process(self, text: str, max_new_tokens: int = 150) -> Dict[str, Any]:
        """
        Runs inference, parses importance & summary, and applies token-overlap guardrail.
        """
        prompt = self._build_prompt(text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Slice generated response beyond prompt
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        parsed = self._parse_output(raw_output)
        guardrail_result = self.guardrail.verify(source_text=text, summary=parsed["summary"])

        return {
            "importance": parsed["importance"],
            "summary": parsed["summary"],
            "guardrail": guardrail_result,
            "raw_output": raw_output,
        }

    def summarize(self, text: str) -> str:
        return self.process(text)["summary"]

    def rank(self, text: str) -> int:
        return self.process(text)["importance"]


if __name__ == "__main__":
    import sys

    print("[TEST] Running sanity check on TelegramIntelModel...")
    model = TelegramIntelModel()

    # Test Sample #3 (Poison Ivy / Lauren LeFranc)
    sample_3 = (
        "A ‘POISON IVY’ series is in the works at HBO.\n\n"
        "• Lauren LeFranc (‘The Penguin’) is in talks to produce the series\n\n"
        "• It would not be set in Matt Reeves' Batman universe\n\n"
        "(Source: Deadline)"
    )

    # Test Sample #5 (Carrie)
    sample_5 = "It is official now, Carrie will return in Avengers Doomsday."

    for idx, sample_text in [(3, sample_3), (5, sample_5)]:
        print("\n" + "=" * 60)
        print(f"Sample #{idx} Input:\n{sample_text}")
        res = model.process(sample_text)
        print(f"\nImportance: {res['importance']}")
        print(f"Summary:    {res['summary']}")
        print(f"Guardrail:  Passed={res['guardrail']['passed']} | Novel Entities={res['guardrail']['novel_entities']}")
        if res['guardrail']['warning']:
            print(f"Guardrail Warning: {res['guardrail']['warning']}")
    print("=" * 60)

