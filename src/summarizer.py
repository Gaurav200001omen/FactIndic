import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Lightweight multilingual LLM optimized for RTX 3050 (4GB VRAM) in FP16
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class FactIndicSummarizer:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[FactIndic] Loading {model_name} on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        if self.device == "cpu":
            self.model.to(self.device)
        self.model.eval()
        print("[FactIndic] Model loaded successfully.")

    def _generate_from_messages(self, messages: list, max_new_tokens: int = 95):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # Greedy decoding minimizes hallucination
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        inference_time = round(time.perf_counter() - start_time, 3)

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        text_out = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return text_out, inference_time

    def build_messages(self, text: str, strategy: str = "factuality") -> list:
        if strategy == "standard":
            system_prompt = (
                "You are a helpful assistant that summarizes text concisely "
                "in the same language and style as the input."
            )
            user_prompt = f"Summarize the following text in 1-2 short sentences:\n\n{text}"
        else:
            system_prompt = (
                "You are a strict, factuality-aware summarization assistant for Indic "
                "and code-mixed languages. Follow these rules strictly:\n"
                "1. Generate a concise 1-2 sentence summary in the EXACT same language/style as the input.\n"
                "2. Preserve ALL key facts, named entities, numbers, percentages, and dates accurately.\n"
                "3. Do NOT add any external or unsupported information.\n"
                "4. Handle code-mixed expressions naturally without distorting meaning."
            )
            user_prompt = (
                "Carefully read the source text below and write a strictly factual, "
                "concise summary without hallucinating any details:\n\n"
                f"Source Text:\n{text}\n\nFactual Summary:"
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def summarize(self, text: str, strategy: str = "factuality", max_new_tokens: int = 95):
        messages = self.build_messages(text, strategy=strategy)
        return self._generate_from_messages(messages, max_new_tokens=max_new_tokens)

    def build_refinement_messages(self, source_text: str, draft_summary: str, feedback: dict) -> list:
        """Build targeted self-correction prompt based on HFS-Indic verifier diagnostics."""
        issues = []
        if feedback.get("hallucinated_numbers"):
            issues.append(
                f"Remove or fix unsupported/hallucinated numbers: {', '.join(feedback['hallucinated_numbers'])}."
            )
        if feedback.get("missing_numbers"):
            issues.append(
                f"Include important missing numbers/dates from the source: {', '.join(feedback['missing_numbers'])}."
            )
        if feedback.get("hfs_indic_score", 1.0) < 0.75:
            issues.append(
                "Ensure every claim is strictly entailed by the source text with no outside assumptions."
            )

        issue_text = "\n".join(f"- {item}" for item in issues)
        system_prompt = (
            "You are a factuality editor for Indic and code-mixed summaries. "
            "Rewrite the draft summary to fix all detected factual errors while keeping it concise (1-2 sentences) "
            "and in the exact same language/style as the source."
        )
        user_prompt = (
            f"Source Text:\n{source_text}\n\n"
            f"Draft Summary:\n{draft_summary}\n\n"
            f"Detected Factuality Issues:\n{issue_text}\n\n"
            "Write ONLY the corrected, strictly factual summary:"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def summarize_with_refine(
        self,
        text: str,
        verifier,
        threshold: float = 0.75,
        max_new_tokens: int = 95,
    ):
        """
        Proposed Innovation: FactIndic-Refine (Closed-Loop Self-Correction)
        1. Generate initial factuality-aware draft.
        2. Verify draft with HFS-Indic.
        3. If HFS-Indic < threshold OR any number is hallucinated/missing, run targeted self-correction.
        4. Keep the candidate with the higher HFS-Indic score (monotonic safety guarantee).
        """
        draft_summary, draft_time = self.summarize(text, strategy="factuality", max_new_tokens=max_new_tokens)
        draft_check = verifier.verify(text, draft_summary)

        needs_refine = (
            draft_check["hfs_indic_score"] < threshold
            or len(draft_check["hallucinated_numbers"]) > 0
            or len(draft_check["missing_numbers"]) > 0
        )

        if not needs_refine:
            return draft_summary, draft_time, draft_check, False

        refine_messages = self.build_refinement_messages(text, draft_summary, draft_check)
        refined_summary, refine_time = self._generate_from_messages(
            refine_messages, max_new_tokens=max_new_tokens
        )
        refined_check = verifier.verify(text, refined_summary)
        total_time = round(draft_time + refine_time, 3)

        # Monotonic selection: only accept refined summary if it improves or preserves factuality
        if (
            refined_check["hfs_indic_score"] >= draft_check["hfs_indic_score"]
            and len(refined_check["hallucinated_numbers"]) <= len(draft_check["hallucinated_numbers"])
        ):
            return refined_summary, total_time, refined_check, True
        else:
            return draft_summary, total_time, draft_check, True


if __name__ == "__main__":
    from factuality_verifier import FactualityVerifier

    sample = (
        "ISRO ne 14 August 2025 ko Sriharikota se ek naya weather satellite "
        "successfully launch kiya. Is satellite ka weight 2275 kg hai aur yeh agle "
        "10 years tak cyclone aur monsoon ka accurate data provide karega."
    )
    summarizer = FactIndicSummarizer()
    verifier = FactualityVerifier(use_nli=False)

    s, t, ver, triggered = summarizer.summarize_with_refine(sample, verifier)
    print(f"\n--- FACTINDIC-REFINE (Triggered={triggered}, Time={t}s) ---")
    print("Summary:", s)
    print("HFS-Indic:", ver["hfs_indic_score"], "| Verdict:", ver["verdict"])
