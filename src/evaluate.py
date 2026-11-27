import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from rouge_score import rouge_scorer
from tqdm import tqdm

from preprocess import load_and_preprocess
from summarizer import FactIndicSummarizer, DEFAULT_MODEL
from factuality_verifier import FactualityVerifier


def compute_rouge(reference: str, prediction: str) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1_p": round(scores["rouge1"].precision, 4),
        "rouge1_r": round(scores["rouge1"].recall, 4),
        "rouge1_f1": round(scores["rouge1"].fmeasure, 4),
        "rougeL_f1": round(scores["rougeL"].fmeasure, 4),
    }


def generate_charts(summary_df: pd.DataFrame, output_path: str = "results/comparison_charts.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "FactIndic: Standard vs. Factuality-Aware vs. FactIndic-Refine (Self-Correction)",
        fontsize=13,
        fontweight="bold",
    )

    strategy_order = ["standard", "factuality", "factindic_refine"]
    labels_map = {
        "standard": "Standard",
        "factuality": "Fact-Prompt",
        "factindic_refine": "FactIndic-Refine",
    }
    colors = ["#9ecae1", "#3182bd", "#08519c", "#fdd0a2", "#fd8d3c", "#d94801"]

    summary_df = summary_df.copy()
    summary_df["strat_rank"] = summary_df["strategy"].map({k: i for i, k in enumerate(strategy_order)})
    summary_df = summary_df.sort_values(["text_type", "strat_rank"])

    groups = summary_df["text_type"] + "\n(" + summary_df["strategy"].map(labels_map) + ")"
    bar_colors = colors[: len(groups)]

    # Chart 1: HFS-Indic Score
    axes[0].bar(groups, summary_df["hfs_indic_score"], color=bar_colors)
    axes[0].set_title("HFS-Indic Factuality Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", labelsize=8)

    # Chart 2: Number Preservation F1
    axes[1].bar(groups, summary_df["num_f1"], color=bar_colors)
    axes[1].set_title("Cross-Script Number/Date F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", labelsize=8)

    # Chart 3: Compression Ratio
    axes[2].bar(groups, summary_df["compression_ratio"], color=bar_colors)
    axes[2].set_title("Average Compression Ratio")
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[Evaluate] Saved chart to {output_path}")


def run_evaluation(model_name: str, limit: int = None, no_nli: bool = False):
    os.makedirs("results", exist_ok=True)
    df = load_and_preprocess("data/factindic_dataset.csv")
    if limit:
        df = df.head(limit)

    summarizer = FactIndicSummarizer(model_name=model_name)
    verifier = FactualityVerifier(use_nli=not no_nli)

    records = []
    strategies = ["standard", "factuality", "factindic_refine"]

    for strategy in strategies:
        print(f"\n[Evaluate] Running {strategy.upper()} on {len(df)} samples...")
        for _, row in tqdm(df.iterrows(), total=len(df)):
            if strategy == "factindic_refine":
                summary, inf_time, fact, refined = summarizer.summarize_with_refine(
                    row["source_text"], verifier=verifier
                )
            else:
                summary, inf_time = summarizer.summarize(row["source_text"], strategy=strategy)
                fact = verifier.verify(row["source_text"], summary)
                refined = False

            rouge = compute_rouge(row["reference_summary"], summary)
            sum_len = len(summary.split())
            comp_ratio = round(sum_len / max(row["source_word_count"], 1), 4)

            records.append({
                "id": row["id"],
                "language": row["language"],
                "text_type": row["text_type"],
                "strategy": strategy,
                "refine_triggered": int(refined),
                "source_len": row["source_word_count"],
                "summary_len": sum_len,
                "compression_ratio": comp_ratio,
                "inference_time_sec": inf_time,
                **rouge,
                "num_precision": fact["num_precision"],
                "num_recall": fact["num_recall"],
                "num_f1": fact["num_f1"],
                "tok_precision": fact["tok_precision"],
                "nli_entailment": fact["nli_entailment"],
                "hfs_indic_score": fact["hfs_indic_score"],
                "verdict": fact["verdict"],
                "hallucinated_numbers": ", ".join(fact["hallucinated_numbers"]),
                "missing_numbers": ", ".join(fact["missing_numbers"]),
                "generated_summary": summary,
            })

    res_df = pd.DataFrame(records)
    res_df.to_csv("results/detailed_predictions.csv", index=False)

    summary_cols = [
        "rouge1_p", "rouge1_r", "rouge1_f1", "rougeL_f1",
        "num_precision", "num_recall", "num_f1",
        "hfs_indic_score", "summary_len", "compression_ratio",
        "inference_time_sec", "refine_triggered",
    ]
    grouped = res_df.groupby(["text_type", "strategy"])[summary_cols].mean().round(4).reset_index()
    grouped.to_csv("results/evaluation_summary.csv", index=False)

    print("\n=== EVALUATION SUMMARY (Monolingual vs Code-Mixed | 3 Strategies) ===")
    print(grouped.to_string(index=False))

    generate_charts(grouped)
    print("\n[Evaluate] Done! Results saved in results/ folder.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FactIndic v2 Evaluation Pipeline")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace model name")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for quick testing")
    parser.add_argument("--no-nli", action="store_true", help="Skip NLI model for faster CPU-only testing")
    args = parser.parse_args()

    run_evaluation(model_name=args.model, limit=args.limit, no_nli=args.no_nli)
