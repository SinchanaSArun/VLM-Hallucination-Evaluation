"""
step3_local_vlm.py — Query open-source VLMs locally (no API key needed)
Computer Vision (534) | Sinchana S Arun (ssa223)

Run once in Colab (GPU runtime recommended — Runtime → Change runtime type → T4 GPU):

    # Install once
    !pip install -q transformers accelerate bitsandbytes Pillow

    # Then run
    !python step3_local_vlm.py

Models used:
    gemini_large : LLaVA-1.5-7B   (llava-hf/llava-1.5-7b-hf)
    gemini_small : BLIP-2 OPT-2.7B (Salesforce/blip2-opt-2.7b)

Both run comfortably in Colab free tier (T4, 15 GB VRAM).
LLaVA-1.5 is ~14 GB download; BLIP-2 is ~6 GB — cached after first run.

The script uses the SAME prompt template and yes/no parser as step3_query_models.py
so step4 and step5 work unchanged.
"""

import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from config import SUBSET_FILE, RESPONSES_FILE, RESULTS_DIR, API_DELAY_SECONDS

# ── Model registry ─────────────────────────────────────────────
MODELS_LOCAL = {
    "llava": {
        "hf_id":  "llava-hf/llava-1.5-7b-hf",
        "family": "llava",
        "label":  "LLaVA-1.5-7B",
    },
    "blip2": {
        "hf_id":  "Salesforce/blip2-opt-2.7b",
        "family": "blip2",
        "label":  "BLIP-2 OPT-2.7B",
    },
}

# Set to ["llava"] to run only LLaVA (faster; still covers all 3 hypotheses)
# Set to ["llava", "blip2"] to also run BLIP-2 for H3 size comparison
RUN_MODELS = ["llava", "blip2"]

PROMPT_TEMPLATE = """{question}

Important: Start your response with exactly 'Yes' or 'No', then explain \
your reasoning briefly in 1-2 sentences."""

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── Yes/No parser ───────────────────────────────────────────────

def parse_yes_no(raw: str) -> str:
    text = raw.strip()
    first_word = re.split(r"[\s,.!?:;]", text)[0].lower()
    if first_word == "yes": return "yes"
    if first_word == "no":  return "no"
    first_sent = re.split(r"[.!?]", text)[0].lower()
    has_yes = bool(re.search(r"\byes\b", first_sent))
    has_no  = bool(re.search(r"\bno\b",  first_sent))
    if has_yes and not has_no: return "yes"
    if has_no  and not has_yes: return "no"
    yes_count = len(re.findall(r"\byes\b", text.lower()))
    no_count  = len(re.findall(r"\bno\b",  text.lower()))
    if yes_count > no_count: return "yes"
    if no_count  > yes_count: return "no"
    return "unclear"


# ── LLaVA query ─────────────────────────────────────────────────

_llava_model = None
_llava_processor = None

def load_llava(hf_id: str):
    global _llava_model, _llava_processor
    if _llava_model is not None:
        return
    from transformers import LlavaForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    print(f"\nLoading LLaVA ({hf_id}) — first run downloads ~14 GB, cached after...")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    _llava_processor = AutoProcessor.from_pretrained(hf_id)
    _llava_model = LlavaForConditionalGeneration.from_pretrained(
        hf_id,
        torch_dtype=torch.float16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    print("  LLaVA loaded.\n")


def query_llava(question: str, image_path: str, hf_id: str) -> str:
    load_llava(hf_id)
    img    = Image.open(image_path).convert("RGB")
    prompt = f"USER: <image>\n{PROMPT_TEMPLATE.format(question=question)}\nASSISTANT:"
    inputs = _llava_processor(text=prompt, images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = _llava_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
        )
    full = _llava_processor.decode(output[0], skip_special_tokens=True)
    # Extract only the ASSISTANT part
    if "ASSISTANT:" in full:
        return full.split("ASSISTANT:")[-1].strip()
    return full.strip()


# ── BLIP-2 query ────────────────────────────────────────────────

_blip2_model = None
_blip2_processor = None

def load_blip2(hf_id: str):
    global _blip2_model, _blip2_processor
    if _blip2_model is not None:
        return
    from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig
    print(f"\nLoading BLIP-2 ({hf_id}) — first run downloads ~6 GB, cached after...")
    bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    _blip2_processor = Blip2Processor.from_pretrained(hf_id)
    _blip2_model = Blip2ForConditionalGeneration.from_pretrained(
        hf_id,
        torch_dtype=torch.float16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    print("  BLIP-2 loaded.\n")


def query_blip2(question: str, image_path: str, hf_id: str) -> str:
    load_blip2(hf_id)
    img    = Image.open(image_path).convert("RGB")
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = _blip2_processor(images=img, text=prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = _blip2_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
        )
    return _blip2_processor.decode(output[0], skip_special_tokens=True).strip()


QUERY_FN = {
    "llava": query_llava,
    "blip2": query_blip2,
}


# ── Core runner ─────────────────────────────────────────────────

def run_experiments(subset, results: dict) -> dict:
    for entry in tqdm(subset, desc="Images"):
        exp_id = entry["exp_id"]
        if exp_id not in results:
            raw_gt = str(entry.get("gt_answer_norm",
                         entry.get("gt_answer", ""))).strip().lower()
            if raw_gt == "1": raw_gt = "yes"
            elif raw_gt == "0": raw_gt = "no"

            results[exp_id] = {
                "exp_id":          exp_id,
                "figure_id":       entry.get("figure_id", ""),
                "question":        entry.get("question", ""),
                "gt_answer":       raw_gt,
                "image_type":      entry["image_type"],
                "ambiguity_level": entry["ambiguity_level"],
                "category":        entry.get("category", ""),
                "subcategory":     entry.get("subcategory", ""),
                "image_path":      entry["image_path"],
                "model_responses": {},
            }

        image_path = entry["image_path"]
        if not Path(image_path).exists():
            tqdm.write(f"  [SKIP] Image not found: {image_path}")
            continue

        for key in RUN_MODELS:
            cfg = MODELS_LOCAL[key]
            if key in results[exp_id]["model_responses"]:
                continue   # resume support

            try:
                raw    = QUERY_FN[cfg["family"]](entry["question"], image_path, cfg["hf_id"])
                parsed = parse_yes_no(raw)
                gt     = results[exp_id]["gt_answer"]

                results[exp_id]["model_responses"][key] = {
                    "model_name":    cfg["label"],
                    "raw_response":  raw,
                    "parsed_answer": parsed,
                    "ground_truth":  gt,
                    "correct":       (parsed == gt),
                    "hallucinated":  (parsed == "unclear"),
                }
                time.sleep(0.2)   # tiny pause — local model, no rate limit needed

            except Exception as exc:
                tqdm.write(f"  [ERROR] {key} / {exp_id}: {exc}")
                results[exp_id]["model_responses"][key] = {
                    "model_name":    cfg["label"],
                    "raw_response":  f"ERROR: {exc}",
                    "parsed_answer": "error",
                    "ground_truth":  results[exp_id]["gt_answer"],
                    "correct":       False,
                    "hallucinated":  True,
                }

        with open(RESPONSES_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


# ── Entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    if not Path(SUBSET_FILE).exists():
        raise FileNotFoundError(
            f"{SUBSET_FILE} not found. Run build_dataset.py first."
        )
    with open(SUBSET_FILE, encoding="utf-8") as f:
        subset = json.load(f)
    print(f"Loaded {len(subset)} entries.  Models: {RUN_MODELS}")

    if Path(RESPONSES_FILE).exists():
        with open(RESPONSES_FILE, encoding="utf-8") as f:
            results = json.load(f)
        print(f"Resuming — {len(results)} entries already in file.")
    else:
        results = {}
        Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    results = run_experiments(subset, results)

    with open(RESPONSES_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    total = sum(len(v["model_responses"]) for v in results.values())
    print(f"\n✓ Done. {total} responses saved to {RESPONSES_FILE}")
    print("  Run step4_score_analyze.py next.")
