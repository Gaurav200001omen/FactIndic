import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Compact multilingual NLI model (~550MB) - supports Hindi, Bengali, English, and Code-Mixed
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# Cross-Script Normalization: Convert Devanagari & Bengali digits to standard ASCII digits
INDIC_DIGIT_MAP = str.maketrans(
    "०१२३४५६७८९০১২৩৪৫৬৭৮৯",
    "01234567890123456789"
)


def normalize_digits(text: str) -> str:
    """Normalize Indic script numerals (Devanagari/Bengali) to ASCII for cross-script matching."""
    return text.translate(INDIC_DIGIT_MAP)


def extract_numbers(text: str) -> set:
    norm = normalize_digits(text)
    return set(re.findall(r"\d+(?:\.\d+)?", norm))


def extract_key_tokens(text: str) -> set:
    """Extract content words / entities (length >= 3) across Indic and Latin scripts."""
    norm = normalize_digits(text.lower())
    tokens = re.findall(r"[\w\u0900-\u097F\u0980-\u09FF]{3,}", norm)
    return set(tokens)


def compute_number_factuality(source: str, summary: str) -> dict:
    src_nums = extract_numbers(source)
    sum_nums = extract_numbers(summary)

    hallucinated = sorted(list(sum_nums - src_nums))
    missing = sorted(list(src_nums - sum_nums))

    if not sum_nums and not src_nums:
        return {
            "num_precision": 1.0,
            "num_recall": 1.0,
            "num_f1": 1.0,
            "hallucinated_numbers": [],
            "missing_numbers": [],
        }
    if not sum_nums:
        return {
            "num_precision": 1.0,
            "num_recall": 0.0,
            "num_f1": 0.0,
            "hallucinated_numbers": [],
            "missing_numbers": missing,
        }

    matched = src_nums.intersection(sum_nums)
    precision = len(matched) / len(sum_nums) if sum_nums else 1.0
    recall = len(matched) / len(src_nums) if src_nums else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "num_precision": round(precision, 4),
        "num_recall": round(recall, 4),
        "num_f1": round(f1, 4),
        "hallucinated_numbers": hallucinated,
        "missing_numbers": missing,
    }


def compute_token_overlap(source: str, summary: str) -> dict:
    src_toks = extract_key_tokens(source)
    sum_toks = extract_key_tokens(summary)
    if not sum_toks:
        return {"tok_precision": 0.0, "tok_recall": 0.0, "tok_f1": 0.0}
    matched = src_toks.intersection(sum_toks)
    precision = len(matched) / len(sum_toks)
    recall = len(matched) / len(src_toks) if src_toks else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tok_precision": round(precision, 4),
        "tok_recall": round(recall, 4),
        "tok_f1": round(f1, 4),
    }


class FactualityVerifier:
    """
    Proposed Cross-Script Hybrid Factuality Metric (HFS-Indic):
        HFS-Indic = 0.5 * P_NLI + 0.3 * P_num + 0.2 * P_tok
    Solves cross-script numerical/entity mismatches in Indic and Code-Mixed summaries.
    """

    def __init__(self, use_nli: bool = True, model_name: str = NLI_MODEL):
        self.use_nli = use_nli
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None

        if self.use_nli:
            try:
                print(f"[HFS-Indic] Loading NLI model {model_name} on {self.device}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                print("[HFS-Indic] NLI model loaded.")
            except Exception as e:
                print(f"[HFS-Indic] Could not load NLI model ({e}). Using rule-based HFS-Indic fallback.")
                self.use_nli = False

    def nli_entailment_score(self, source: str, summary: str) -> float:
        if not self.use_nli or self.model is None:
            return None
        inputs = self.tokenizer(
            source, summary, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
        # index 0 = entailment, 1 = neutral, 2 = contradiction
        return round(float(probs[0].item()), 4)

    def verify(self, source: str, summary: str) -> dict:
        num_metrics = compute_number_factuality(source, summary)
        tok_metrics = compute_token_overlap(source, summary)
        nli_score = self.nli_entailment_score(source, summary)

        if nli_score is not None:
            hfs_indic = round(
                0.5 * nli_score
                + 0.3 * num_metrics["num_precision"]
                + 0.2 * tok_metrics["tok_precision"],
                4,
            )
        else:
            hfs_indic = round(
                0.6 * num_metrics["num_precision"]
                + 0.4 * tok_metrics["tok_precision"],
                4,
            )

        has_num_hallucination = len(num_metrics["hallucinated_numbers"]) > 0
        if hfs_indic >= 0.70 and not has_num_hallucination:
            verdict = "Factually Consistent"
        else:
            verdict = "Potential Hallucination"

        return {
            **num_metrics,
            **tok_metrics,
            "nli_entailment": nli_score if nli_score is not None else -1.0,
            "hfs_indic_score": hfs_indic,
            "verdict": verdict,
        }
