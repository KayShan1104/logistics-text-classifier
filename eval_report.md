# Evaluation Report: Logistics Text Classification

## Dataset Statistics

| Metric | Value |
|--------|-------|
| Total samples | 520 |
| Categories | 8 |
| Samples per category | 65 |
| Training set | 416 (80%) |
| Test set | 104 (20%) |

### Category Distribution

| Category | Samples | Description |
|----------|---------|-------------|
| shipping_delay | 65 | Shipping delays and ETA issues |
| customs_clearance | 65 | Customs and clearance problems |
| tracking_issue | 65 | Tracking and monitoring anomalies |
| billing_dispute | 65 | Billing and payment disputes |
| schedule_inquiry | 65 | Schedule and voyage inquiries |
| cargo_damage | 65 | Cargo damage and claims |
| booking_request | 65 | Booking and reservation requests |
| general | 65 | General inquiries and support |

## Model Comparison

| Model | Parameters | Trainable | Method | Accuracy | F1 (weighted) | F1 (macro) |
|-------|-----------|-----------|--------|----------|---------------|------------|
| BERT-base-chinese | 102M | 102M | Full fine-tuning | **0.9615** | **0.9616** | **0.9612** |
| qwen-plus (API) | ~100B | 0 | Zero-shot prompt | 0.8558 | 0.8437 | 0.8416 |
| Qwen2.5-1.5B + LoRA | 1.5B | ~8M (0.5%) | LoRA (r=16) | pending | pending | pending |

## Per-Class Metrics

### BERT Fine-Tuned (bert-base-chinese)

| Category | Precision | Recall | F1 | Support |
|----------|-----------|--------|----|---------|
| shipping_delay | 0.9000 | 0.9000 | 0.9000 | 10 |
| customs_clearance | 0.9231 | 1.0000 | 0.9600 | 12 |
| tracking_issue | 0.8750 | 1.0000 | 0.9333 | 14 |
| billing_dispute | 1.0000 | 1.0000 | 1.0000 | 13 |
| schedule_inquiry | 1.0000 | 1.0000 | 1.0000 | 13 |
| cargo_damage | 1.0000 | 0.8750 | 0.9333 | 16 |
| booking_request | 1.0000 | 1.0000 | 1.0000 | 12 |
| general | 1.0000 | 0.9286 | 0.9630 | 14 |

### qwen-plus Zero-Shot

| Category | Precision | Recall | F1 | Support |
|----------|-----------|--------|----|---------|
| shipping_delay | 1.0000 | 0.6000 | 0.7500 | 10 |
| customs_clearance | 0.9231 | 1.0000 | 0.9600 | 12 |
| tracking_issue | 0.8000 | 0.8571 | 0.8276 | 14 |
| billing_dispute | 0.7647 | 1.0000 | 0.8667 | 13 |
| schedule_inquiry | 1.0000 | 0.9231 | 0.9600 | 13 |
| cargo_damage | 0.8889 | 1.0000 | 0.9412 | 16 |
| booking_request | 0.7059 | 1.0000 | 0.8276 | 12 |
| general | 1.0000 | 0.4286 | 0.6000 | 14 |

### F1 Score by Category

| Category | BERT FT | Zero-Shot | Gap |
|----------|---------|-----------|-----|
| shipping_delay | 0.9000 | 0.7500 | +0.1500 |
| customs_clearance | 0.9600 | 0.9600 | 0.0000 |
| tracking_issue | 0.9333 | 0.8276 | +0.1057 |
| billing_dispute | 1.0000 | 0.8667 | +0.1333 |
| schedule_inquiry | 1.0000 | 0.9600 | +0.0400 |
| cargo_damage | 0.9333 | 0.9412 | -0.0079 |
| booking_request | 1.0000 | 0.8276 | +0.1724 |
| general | 0.9630 | 0.6000 | +0.3630 |

## Confusion Matrix (BERT Fine-Tuned)

| True \ Pred | delay | customs | tracking | billing | schedule | damage | booking | general |
|-------------|-------|---------|----------|---------|----------|--------|---------|---------|
| delay | 9 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| customs | 0 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| tracking | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 |
| billing | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 0 |
| schedule | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| damage | 1 | 1 | 0 | 0 | 0 | 14 | 0 | 0 |
| booking | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| general | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 13 |

## Key Findings

### 1. Fine-tuning vs Zero-Shot

BERT fine-tuning (96.15%) outperforms qwen-plus zero-shot (85.58%) by **10.6 percentage points** in accuracy. This demonstrates that for domain-specific classification tasks, a relatively small labeled dataset (520 samples) combined with targeted fine-tuning produces significantly better results than a much larger model (100B+ parameters) with zero-shot prompting.

### 2. Largest Gap: General Category

The `general` category shows the biggest performance gap (+36.3% F1 for BERT). Zero-shot LLMs tend to "over-interpret" general inquiries as specific categories — e.g., classifying "What payment methods do you support?" as a billing issue. Fine-tuning teaches the model that not every query maps to a specific business category.

### 3. Only Category Where Zero-Shot Wins

`cargo_damage` is the only category where zero-shot slightly outperformed fine-tuning (-0.8%). This is likely because damage-related vocabulary (破损, 损坏, 碎裂) is already strongly associated with the concept in LLM pre-training corpora, leaving little room for improvement through fine-tuning.

### 4. Parameter Efficiency

BERT fine-tunes all 102M parameters. Qwen-LoRA (pending) would train only ~8M parameters (0.5% of 1.5B) while aiming to match or exceed BERT's performance. This tradeoff between parameter efficiency and accuracy is a key consideration in production deployments.

## Training Configuration (BERT)

| Hyperparameter | Value |
|---------------|-------|
| Model | bert-base-chinese |
| Max sequence length | 64 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Epochs | 3 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss |
| Dropout | 0.1 |

## Architecture

```
Input text
  -> Tokenizer (bert-base-chinese)
    -> BERT-base-chinese (102M params, 12 layers, 768d)
      -> [CLS] token embedding (768d)
        -> Dropout(0.1)
          -> Linear(768 -> 8)
            -> CrossEntropyLoss (training) / Softmax (inference)
```
