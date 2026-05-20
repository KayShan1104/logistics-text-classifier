"""
Model Evaluation Comparison

Compares all available models (BERT fine-tuned, zero-shot, LoRA) and prints
a side-by-side metrics table with per-class F1 breakdown.

Usage: python evaluate.py
"""

import json
import os

LABELS = [
    "shipping_delay", "customs_clearance", "tracking_issue",
    "billing_dispute", "schedule_inquiry", "cargo_damage",
    "booking_request", "general",
]


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def main():
    bert = load_json("models/eval_results.json")
    zeroshot = load_json("models/eval_results_zeroshot.json")
    lora = load_json("models/eval_results_lora.json")

    models = {
        "BERT-base-chinese": ("accuracy", "f1_weighted", "f1_macro", "Fine-tuned", bert),
        "qwen-plus (API)": ("zeroshot_accuracy", "zeroshot_f1_weighted", "zeroshot_f1_macro", "Zero-shot", zeroshot),
        "Qwen2.5-1.5B + LoRA": ("lora_accuracy", "lora_f1_weighted", "lora_f1_macro", "LoRA (r=16)", lora),
    }

    print(f"{'='*70}")
    print(f"Model Comparison")
    print(f"{'='*70}")

    # Summary table
    print(f"\n{'Model':<28} {'Method':<15} {'Accuracy':>10} {'F1(wtd)':>10} {'F1(macro)':>10}")
    print(f"  {'-'*28}-{'-'*15}-{'-'*10}-{'-'*10}-{'-'*10}")

    for name, (acc_k, f1w_k, f1m_k, method, data) in models.items():
        if data is None:
            print(f"  {name:<28} {method:<15} {'N/A':>10} {'N/A':>10} {'N/A':>10}")
        else:
            acc = data.get(acc_k, "N/A")
            f1w = data.get(f1w_k, "N/A")
            f1m = data.get(f1m_k, "N/A")
            acc_s = f"{acc:.4f}" if isinstance(acc, float) else str(acc)
            f1w_s = f"{f1w:.4f}" if isinstance(f1w, float) else str(f1w)
            f1m_s = f"{f1m:.4f}" if isinstance(f1m, float) else str(f1m)
            print(f"  {name:<28} {method:<15} {acc_s:>10} {f1w_s:>10} {f1m_s:>10}")

    # Per-class F1
    print(f"\n{'Category':<22}", end="")
    for name in models:
        print(f" {name[:18]:>18}", end="")
    print()
    print(f"  {'-'*22}", end="")
    for _ in models:
        print(f" {'-'*18}", end="")
    print()

    for label_name in LABELS:
        print(f"  {label_name:<22}", end="")
        for name, (acc_k, f1w_k, f1m_k, method, data) in models.items():
            if data is None or "per_class" not in data:
                print(f" {'N/A':>18}", end="")
            else:
                row = data["per_class"].get(label_name, {})
                f1 = row.get("f1-score")
                f1_s = f"{f1:.4f}" if f1 is not None else "N/A"
                print(f" {f1_s:>18}", end="")
        print()

    # Key insights
    print(f"\nKey Insights:")
    if bert and zeroshot:
        diff = (bert["accuracy"] - zeroshot["zeroshot_accuracy"]) * 100
        print(f"  1. BERT fine-tuning beats zero-shot by {diff:.1f}% accuracy")
        print(f"     -> Domain-specific fine-tuning > large model zero-shot for classification")

        # Worst zero-shot category
        worst = min(zeroshot["per_class"].items(), key=lambda x: x[1].get("recall", 1))
        best = max(zeroshot["per_class"].items(), key=lambda x: x[1].get("f1-score", 0))
        print(f"  2. Zero-shot weakest: {worst[0]} (recall: {worst[1].get('recall', 0):.4f})")
        print(f"     -> LLMs tend to 'over-interpret' general queries into specific categories")
        print(f"  3. Zero-shot strongest: {best[0]} (F1: {best[1].get('f1-score', 0):.4f})")

    if not lora:
        print(f"  4. Qwen-LoRA: pending (run Colab notebook to generate results)")


if __name__ == "__main__":
    main()
