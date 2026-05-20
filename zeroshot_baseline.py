"""
Zero-Shot Baseline Evaluation using qwen-plus API

Classifies the same test set using qwen-plus zero-shot prompt as a baseline
for comparison with fine-tuned models.

Requires DASHSCOPE_API_KEY in .env.

Usage: python zeroshot_baseline.py
"""

import json
import os
import random
from collections import Counter
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score, classification_report

load_dotenv()

LABELS = [
    "shipping_delay", "customs_clearance", "tracking_issue",
    "billing_dispute", "schedule_inquiry", "cargo_damage",
    "booking_request", "general",
]

# Import dataset from train_bert module
import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_bert import DATA_SEEDS


def build_test_set():
    texts, labels = [], []
    for label_name, examples in DATA_SEEDS.items():
        for text in examples:
            texts.append(text)
            labels.append(label_name)
    random.seed(42)
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    split_point = int(len(texts) * 0.8)
    test_texts = texts[split_point:]
    test_labels = labels[split_point:]
    return test_texts, test_labels


def main():
    test_texts, test_labels = build_test_set()
    print(f"Zero-shot evaluation: {len(test_texts)} test samples")
    print(f"Model: qwen-plus (via Dashscope API)")

    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ANTHROPIC_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    labels_str = ", ".join(LABELS)
    system_prompt = (
        f"You are a logistics intent classification assistant. "
        f"Classify the user's message into one of these categories: {labels_str}. "
        f"Return only the category name, nothing else."
    )

    def predict(text):
        try:
            resp = client.chat.completions.create(
                model="qwen-plus",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0.0,
                max_tokens=20,
            )
            result = resp.choices[0].message.content.strip().lower()
            for label in LABELS:
                if label in result:
                    return label
            return result
        except Exception as e:
            print(f"  API Error: {e}")
            return "error"

    # Demo
    print("\nDemo predictions:")
    demos = [
        "我的包裹已经晚了一周了，到底什么情况？",
        "下一班到鹿特丹的船期是什么时候？",
        "货物卡在海关了，怎么加快清关速度？",
        "你们公司支持哪些支付方式？",
        "收到的货物外包装破损，里面东西也坏了",
    ]
    for text in demos:
        pred = predict(text)
        print(f"  '{text}' -> {pred}")

    # Batch evaluation
    print(f"\nBatch evaluating ({len(test_texts)} samples)...")
    preds, true_labels = [], []
    for i, (text, true_label) in enumerate(zip(test_texts, test_labels)):
        pred = predict(text)
        if pred == "error":
            continue
        preds.append(pred)
        true_labels.append(true_label)
        if (i + 1) % 20 == 0:
            print(f"  Evaluated {i+1}/{len(test_texts)} | Accuracy: {accuracy_score(true_labels, preds):.4f}")

    acc = accuracy_score(true_labels, preds)
    f1 = f1_score(true_labels, preds, average="weighted", labels=LABELS)
    report = classification_report(true_labels, preds, labels=LABELS, output_dict=True, zero_division=0)

    print(f"\n{'='*50}")
    print(f"Zero-Shot Results: Accuracy={acc:.4f}, F1(weighted)={f1:.4f}")

    eval_results = {
        "zeroshot_accuracy": round(acc, 4),
        "zeroshot_f1_weighted": round(f1, 4),
        "zeroshot_f1_macro": round(report["macro avg"]["f1-score"], 4),
        "per_class": {n: {
            "precision": round(report[n]["precision"], 4),
            "recall": round(report[n]["recall"], 4),
            "f1-score": round(report[n]["f1-score"], 4),
            "support": int(report[n]["support"]),
        } for n in LABELS},
        "model": "qwen-plus",
        "method": "zero-shot prompt",
        "test_size": len(test_texts),
    }
    with open("models/eval_results_zeroshot.json", "w") as f:
        json.dump(eval_results, f, ensure_ascii=False, indent=2)
    print("Results saved to models/eval_results_zeroshot.json")


if __name__ == "__main__":
    main()
