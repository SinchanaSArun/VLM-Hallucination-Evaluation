# Evaluating Visual Hallucinations in Vision-Language Models

**Computer Vision (534) · Sinchana S Arun (ssa223)**

A controlled experiment evaluating how LLaVA-1.5-7B and BLIP-2 OPT-2.7B respond to visually ambiguous images, inspired by the [HallusionBench](https://github.com/tianyi-lab/HallusionBench) benchmark.

---

## Key Findings

| Hypothesis | Prediction | Result |
|---|---|---|
| H1 — Ambiguity Effect | Accuracy decreases as ambiguity increases | ❌ V-shaped pattern (low=40%, medium=6.7%, high=40%) |
| H2 — Illusion Effect | Worse on illusion images than standard | ❌ Reversed — illusion=40% > standard=20% |
| H3 — Model Scale Effect | Larger model performs better | ✅ LLaVA 28.9% vs BLIP-2 0% |

**Takeaway:** VLM difficulty does not follow human-perceived difficulty. BLIP-2's 0% accuracy reflects a complete instruction-following failure, not a perception failure — it was never fine-tuned to emit Yes/No responses.

---

## Results Summary

| Model | Overall Acc | Halluc. Rate | Illusion Acc | Standard Acc | Low Ambig | Med Ambig | High Ambig |
|---|---|---|---|---|---|---|---|
| LLaVA-1.5-7B | 28.9% | 55.6% | 40.0% | 20.0% | 40.0% | 6.7% | 40.0% |
| BLIP-2 OPT-2.7B | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

---

## Charts

| H1 — Accuracy vs Ambiguity | H2 — Illusion vs Standard |
|---|---|
| ![H1](results/charts/h1_accuracy_vs_ambiguity.png) | ![H2](results/charts/h2_illusion_vs_standard.png) |

| H3 — Model Scale | Full Summary |
|---|---|
| ![H3](results/charts/h3_overall_accuracy.png) | ![Summary](results/charts/full_summary_table.png) |

---

## Dataset

45 synthetic images generated with matplotlib, categorised as:
- **20 illusion / high ambiguity** — Müller-Lyer, Ebbinghaus, Ponzo, Zöllner, checker-shadow, Rubin vase, Necker cube, etc.
- **15 standard VD / medium ambiguity** — size, count, orientation, and colour comparisons
- **10 standard LI / low ambiguity** — simple shape identification

Each image is paired with a binary yes/no question and verified ground truth, matching the HallusionBench taxonomy.

---

## Reproduce

**Easiest:** Open the Colab notebook (T4 GPU required)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1KvNb90HuP_HmSvkfF7D8_YWumGNY_0tu)

Run cells top to bottom. The notebook:
1. Installs dependencies
2. Generates all 45 images
3. Runs LLaVA + BLIP-2 (~20–40 min)
4. Scores results and tests hypotheses
5. Generates charts

**Local (Linux/Mac):**
```bash
pip install -r requirements.txt
python build_dataset.py        # generate images → results/subset.json
python step3_local_vlm.py      # query models   → results/model_responses.json
python step4_score_analyze.py  # score + print hypothesis verdicts
python step5_generate_report.py # generate charts → results/charts/
```
Requires a CUDA GPU for step3. CPU will work but is very slow.

---

## Models

| Model | HuggingFace ID | Params | Quantization |
|---|---|---|---|
| LLaVA-1.5 | [llava-hf/llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | 7B | 4-bit (BnB) |
| BLIP-2 OPT | [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b) | 2.7B | 8-bit (BnB) |

---

## Repository Structure

```
vlm-hallucination-eval/
├── build_dataset.py                          # generate synthetic images + subset.json
├── step3_local_vlm.py                        # query LLaVA + BLIP-2 locally
├── step4_score_analyze.py                    # score results, test hypotheses
├── step5_generate_report.py                  # generate charts
├── config.py                                 # paths and settings
├── requirements.txt
├── CV534_VLM_Hallucination_Experiment.ipynb  # full Colab notebook
└── results/
    ├── subset.json           # 45 image entries with questions + ground truth
    ├── model_responses.json  # raw model outputs
    ├── scores.csv            # per-entry scores
    ├── summary.csv           # aggregate metrics per model
    └── charts/               # all figures
```

---

## Reference

Luo, F., Yang, T., Shi, Y., Yuan, C., Zhang, H., & Wang, H. (2024). HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models. *CVPR 2024*.
