# FactIndic v2: Self-Correcting Factuality-Aware Summarization for Indic & Code-Mixed Languages
**Course:** CSET 346 – Natural Language Processing  
**Instructor:** Dr. Geetanjali Singh  

## Key Innovations
1. **Closed-Loop Self-Correction (`FactIndic-Refine`):** Rather than only detecting hallucinations after generation, FactIndic automatically feeds verifier diagnostics (exact hallucinated or omitted numbers/dates and low entailment warnings) back into the LLM for targeted self-correction, using monotonic selection so factuality never degrades.
2. **Cross-Script Hybrid Factuality Metric (`HFS-Indic`):** Solves cross-script mismatches between Devanagari/Bengali numerals and Romanized/English code-mixed text using:
   `HFS-Indic = 0.5 * P_NLI + 0.3 * P_num + 0.2 * P_tok`

## Hardware Optimization
Designed for **NVIDIA RTX 3050 (4GB VRAM)** using `Qwen/Qwen2.5-1.5B-Instruct` in FP16 (~3.1 GB VRAM) and `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (~550 MB).

## Project Structure
```text
FactIndic_Project_v2/
├── data/
│   └── factindic_dataset.csv      # 20 curated samples (Hindi, Hinglish, Bengali, Banglish)
├── src/
│   ├── preprocess.py              # Unicode NFC normalization & dataset loading
│   ├── factuality_verifier.py     # Innovation 2: HFS-Indic cross-script hybrid metric
│   ├── summarizer.py              # Innovation 1: FactIndic-Refine closed-loop self-correction
│   └── evaluate.py                # 3-way benchmark (Standard vs Factuality vs Refine) & charts
├── results/                       # Auto-generated CSV metrics & comparison bar charts
├── app.py                         # Interactive 3-way Streamlit demo UI
├── requirements.txt
├── TEAM_WORK_DIVISION.md
└── README.md
```

## Quick Start (Windows)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
*(If PyTorch installs CPU-only, run: `pip install torch --index-url https://download.pytorch.org/whl/cu121`)*

### Run Evaluation
```bash
# Quick 4-sample test
python src/evaluate.py --limit 4

# Full 20-sample 3-way evaluation
python src/evaluate.py
```

### Launch Live Demo
```bash
streamlit run app.py
```
