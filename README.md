# SMM4H-HeaRD 2026: Multilingual ADE Detection and Clinical Impact Span Detection

**DNT at #SMM4H-HeaRD 2026**

Source code for the paper: *"Transformer-based and Large Language Model Approaches for Multilingual ADE Detection and Opioid Impact Span Detection"*

---

## 📋 Overview

This repository contains the implementation of our systems for two tasks at the **SMM4H-HeaRD 2026** shared task on health-related text mining from social media:

- **Task 1**: Multilingual Adverse Drug Event (ADE) Detection
- **Task 7**: Clinical and Social Impact Span Detection in Opioid Use Narratives

Our research explores the trade-offs between specialized transformer models (DeBERTa, XLM-RoBERTa, InfoXLM) and large language models (Qwen3.5-9B-Base) with parameter-efficient fine-tuning using LoRA.

---

## 🎯 Tasks

### Task 1: Multilingual ADE Detection

**Task Type**: Binary classification
**Languages**: German, French, Russian, English, Mandarin, Japanese (training) + Farsi (unseen in test)

Detect whether a user-generated post contains a mention of an Adverse Drug Event (ADE) across multiple languages.

### Task 7: Opioid Impact Span Detection

**Task Type**: Named Entity Recognition (NER) - Sequence Labeling
**Entity Types**: `ClinicalImpacts` and `SocialImpacts`

Identify exact text spans describing:

- **ClinicalImpacts**: Health-related consequences (withdrawal, depression, overdose, etc.)
- **SocialImpacts**: Societal consequences (job loss, legal issues, relationship problems, etc.)

---

## 🏗️ Directory Structure

```
src/
├── task1/                          # Task 1: Multilingual ADE Detection
│   ├── data/                        # Datasets
│   │   ├── train_data_SMM4H_2026_Task_1.csv
│   │   ├── dev_data_SMM4H_2026_Task_1.csv
│   │   ├── train_data_cadec_translated.csv
│   │   └── dev_data_cadec_translated.csv
│   ├── ensemble.ipynb               # Ensemble methods for final predictions
│   ├── finetune_encoder.ipynb       # Fine-tuning encoder models (InfoXLM, XLM-RoBERTa)
│   └── finetune_qwen.ipynb          # Fine-tuning Qwen LLM with LoRA
│
├── task7/                          # Task 7: Opioid Impact Span Detection
│   ├── data/                        # Datasets
│   │   ├── new_train_data.csv
│   │   ├── new_dev_data.csv
│   │   └── test/                    # Test data
│   ├── finetune_bert_bio.ipynb      # DeBERTa-Large with BIO labeling (5 classes)
│   ├── finetune_bert_no_bio.ipynb   # DeBERTa-Large with simplified labeling (3 classes)
│   ├── finetune_qwen.ipynb          # Qwen3.5-9B-Base with instruction-tuning
│   └── script_split_data.py         # Data preprocessing utility
│
└── README.md                        # This file
```

---

## 🤖 Modeling Approaches

### Task 1 Models

| Model                     | Type                      | Parameters | Description                     |
| ------------------------- | ------------------------- | ---------- | ------------------------------- |
| **XLM-RoBERTa**     | Multilingual Transformer  | ~270M      | Pre-trained on 100 languages    |
| **InfoXLM**         | Cross-lingual Transformer | ~270M      | Enhanced cross-lingual transfer |
| **Qwen3.5-9B-Base** | Large Language Model      | 9B         | Instruction-tuned with LoRA     |

**Ensemble Methods Explored**:

- Hard Voting (Majority)
- Soft Voting (average probabilities)
- Weighted Soft Voting (macro F1-weighted)
- Max Confidence Voting
- Unanimous Voting (high precision)
- At Least One Voting (high recall)

### Task 7 Models

| Model                     | Labeling Scheme | Classes   | Description                                                               |
| ------------------------- | --------------- | --------- | ------------------------------------------------------------------------- |
| **DeBERTa-Large**   | BIO             | 5 classes | O, B-ClinicalImpacts, I-ClinicalImpacts, B-SocialImpacts, I-SocialImpacts |
| **DeBERTa-Large**   | Simplified      | 3 classes | O, ClinicalImpacts, SocialImpacts                                         |
| **Qwen3.5-9B-Base** | Instruction     | N/A       | Generative approach with confidence extraction                            |

---

## 📊 Key Results

### Task 1: Multilingual ADE Detection

**Development Set**:

| Model                          | Macro F1         |
| ------------------------------ | ---------------- |
| Qwen                           | 0.8543           |
| RoBERTa                        | 0.8370           |
| InfoXLM                        | 0.8360           |
| **Soft Voting Ensemble** | **0.8610** |

**Test Set**:

| Approach             | Macro F1 (All Languages) | Farsi (Zero-shot) |
| -------------------- | ------------------------ | ----------------- |
| Qwen (standalone)    | **0.6623**              | 0.4865            |
| Soft Voting Ensemble | 0.5987                   | **0.5304**  |

**Key Finding**: While Qwen achieves best overall performance, the ensemble demonstrates superior cross-lingual transfer to unseen Farsi.

### Task 7: Opioid Impact Span Detection

**Development Set**:

| Approach         | Strict F1        | Relaxed F1       |
| ---------------- | ---------------- | ---------------- |
| Qwen             | 0.2604           | 0.2961           |
| DeBERTa + BIO    | 0.4881           | **0.6170** |
| DeBERTa + Simple | **0.5000** | 0.5873           |

**Test Set**:

| Approach                   | Strict F1        | Relaxed F1       |
| -------------------------- | ---------------- | ---------------- |
| DeBERTa + BIO              | 0.4840           | 0.5640           |
| **DeBERTa + Simple** | **0.5000** | **0.5830** |
| Team Mean                  | 0.46             | 0.55             |
| Team Median                | 0.48             | 0.58             |

**Key Finding**: The simplified non-BIO labeling generalizes better to the test set despite lower dev performance, demonstrating that simpler labeling schemes can reduce overfitting in NER tasks.

---

## 🚀 Usage

### Requirements

```bash
pip install torch transformers datasets seqeval pandas numpy scikit-learn tqdm
pip install bitsandbytes  # For Qwen quantization (optional)
```

### Task 1 Usage

1. **Train a model**:

   - Open `finetune_encoder.ipynb` for XLM-RoBERTa/InfoXLM
   - Open `finetune_qwen.ipynb` for Qwen LLM
2. **Generate ensemble predictions**:

   - Run individual model predictions first
   - Use `ensemble.ipynb` to combine predictions using various voting schemes

### Task 7 Usage

1. **Split data** (if needed):

   ```bash
   python task7/script_split_data.py
   ```
2. **Train a model**:

   - `finetune_bert_bio.ipynb` - DeBERTa with BIO labeling
   - `finetune_bert_no_bio.ipynb` - DeBERTa with simplified labeling
   - `finetune_qwen.ipynb` - Qwen LLM with instruction-tuning
3. **Inference**: Each notebook contains inference code for generating test predictions

---

## 🔧 Key Implementation Details

### LoRA Configuration (for Qwen models)

```python
lora_config = {
    "r": 8,                      # Rank
    "alpha": 32,                 # Scaling factor
    "dropout": 0.1,              # Dropout
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bias": "none"
}
```

### Training Hyperparameters

**Task 1**:

- Batch size: 8 (with gradient accumulation ×2)
- Learning rate: 2e-5 (encoder), 5e-5 (LLM)
- Epochs: 10
- Warmup ratio: 0.1
- Label smoothing: 0.1

**Task 7**:

- Batch size: 8 (with gradient accumulation ×2)
- Learning rate: 5e-5
- Epochs: 10
- Warmup ratio: 0.1
- Max length: 256 tokens

### Evaluation Metrics

**Task 1**: Unweighted Macro F1-score (balances performance across languages)

**Task 7**:

- **Strict F1**: Exact span match required (seqeval)
- **Relaxed F1**: Partial overlap rewards (custom implementation)

---

## 🎓 Key Findings

1. **LLMs vs Specialized Transformers**: Specialized transformer models (DeBERTa) significantly outperform LLMs (Qwen) for token-level NER tasks, while both approaches are competitive for document-level classification.
2. **Labeling Scheme Impact**: Simplified non-BIO labeling generalizes better to unseen data despite lower development set performance, suggesting that simpler label sets reduce overfitting.
3. **Ensemble Benefits**: Ensembles improve cross-lingual transfer to zero-shot languages, even when individual models perform well on training languages.
4. **Efficiency**: LoRA allows effective fine-tuning of 9B parameter models with limited GPU memory (RTX Pro 6000 Blackwell with bfloat16).

---

## 📝 Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{dnt2024smm4h,
  title={Transformer-based and Large Language Model Approaches for Multilingual ADE Detection and Opioid Impact Span Detection},
  author={Anonymous},
  booktitle={Proceedings of the 9th Social Media Mining for Health ({SMM4H}) Workshop and Shared Task at {COLING} 2026},
  year={2026}
}
```

---

## 🔗 Links

- **SMM4H-HeaRD 2026 Workshop**: [Official Website](https://healthlanguage.org/smm4h-2026/)
- **Dataset**: [SMM4H-HeaRD 2026 Overview Paper](https://arxiv.org/xxxx.xxxxx)

---

## 📄 License

This code is provided for research purposes. Please refer to the respective dataset licenses for usage restrictions.

---

**Last Updated**: April 2026
