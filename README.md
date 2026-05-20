# Logistics Text Classifier

A fine-tuned BERT-based text classifier for logistics intent recognition. Built as a portfolio project demonstrating PyTorch model training, evaluation, and deployment.

## Problem

Automatically classify customer messages into 8 logistics business categories for routing to the appropriate handling team.

## Categories

| Category | Description | Example |
|----------|-------------|---------|
| shipping_delay | Shipping delays | "My package is a week late" |
| customs_clearance | Customs issues | "Cargo stuck at customs" |
| tracking_issue | Tracking anomalies | "Can't find my tracking number" |
| billing_dispute | Billing disputes | "The freight bill is wrong" |
| schedule_inquiry | Schedule inquiries | "Next ship to Rotterdam?" |
| cargo_damage | Cargo damage | "Package arrived damaged" |
| booking_request | Booking requests | "Want to book a 40HQ from Ningbo" |
| general | General inquiries | "What payment methods do you support?" |

## Model Comparison

| Model | Parameters | Trainable | Method | Accuracy | F1 (weighted) |
|-------|-----------|-----------|--------|----------|---------------|
| BERT-base-chinese | 102M | 102M | Full fine-tuning | **0.9615** | **0.9616** |
| qwen-plus (API) | ~100B | 0 | Zero-shot prompt | 0.8558 | 0.8437 |
| Qwen2.5-1.5B + LoRA | 1.5B | ~8M (0.5%) | LoRA (r=16) | pending | pending |

**Key finding**: BERT fine-tuning outperforms qwen-plus zero-shot by 10.6% accuracy, demonstrating that domain-specific labeled data + fine-tuning beats large model zero-shot for classification tasks.

## Dataset

- **Size**: 520 labeled samples, 8 classes (65 each)
- **Source**: Manually crafted (simulated logistics customer service scenarios)
- **Split**: 416 train (80%) / 104 test (20%)

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Train BERT Classifier

```bash
python train_bert.py
```

Outputs: `models/logistics_bert_classifier.pt`, `models/eval_results.json`

### Zero-Shot Baseline

```bash
python zeroshot_baseline.py
```

Requires `DASHSCOPE_API_KEY` in `.env`. Outputs: `models/eval_results_zeroshot.json`

### Serve

```bash
python serve.py
# or: uvicorn serve:app --host 0.0.0.0 --port 8000
```

Test:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "My package is a week late"}'
```

### Evaluate & Compare

```bash
python evaluate.py
```

Prints comparison table across all available models.

## Architecture

### BERT Classifier
```
BERT-base-chinese (102M)
  -> [CLS] token (768d)
     -> Dropout(0.1)
        -> Linear(768 -> 8) -> Logits
```

### LoRA (Qwen)
```
Qwen2.5-1.5B-Instruct
  -> LoRA (r=16, alpha=32)
     -> target_modules: [q_proj, v_proj]
     -> trainable: ~8M (0.5%)
```

### Training Hyperparameters (BERT)
- Batch Size: 16
- Learning Rate: 2e-5
- Epochs: 3
- Optimizer: AdamW
- Max Sequence Length: 64

## Project Structure

```
logistics-text-classifier/
├── train_bert.py           # BERT full fine-tuning pipeline
├── zeroshot_baseline.py    # Zero-shot evaluation via qwen-plus API
├── evaluate.py             # Multi-model comparison
├── serve.py                # FastAPI inference service
├── requirements.txt
├── README.md
└── models/
    ├── logistics_bert_classifier.pt  # Trained weights (not in git, >100MB)
    ├── label_map.json                # Label ID -> name mapping
    ├── eval_results.json             # BERT evaluation metrics
    └── eval_results_zeroshot.json    # Zero-shot evaluation metrics
```

## Interview Talking Points

1. **End-to-end ML pipeline**: data preparation → tokenization → model training → evaluation → deployment
2. **Fine-tuning vs zero-shot**: measured 10.6% accuracy gap, identified which categories benefit most from fine-tuning (general +36.3% recall)
3. **Parameter-efficient fine-tuning**: LoRA trains <1% of parameters while retaining base model capabilities
4. **Production readiness**: FastAPI service with batch inference, health checks, and confidence scoring
