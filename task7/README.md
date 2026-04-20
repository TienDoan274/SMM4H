# Task 7: Clinical and Social Impact Span Detection

Source code for SMM4H-HeaRD 2026 Task 7 - Detection of ClinicalImpacts and SocialImpacts in opioid use narratives.

## ⚠️ Status

**This task is currently under refactoring.** The codebase is being reorganized into modular OOP packages following the same pattern as Task 1.

### 🔄 Work in Progress

The refactoring includes:
- Modular Python package structure
- Data loading and preprocessing utilities
- Tokenizer classes for different model types
- Training utilities with proper metrics
- Inference utilities with confidence extraction
- Clean separation of concerns

### 📋 Current Files

See [../REFACTOR_SUMMARY.md](../REFACTOR_SUMMARY.md) for detailed refactoring progress.

## 🔗 Expected Structure (To Be Created)

Similar to Task 1, the codebase will be organized as:

```
task7_src/
├── data/
│   ├── loader.py          # NER dataset loading
│   └── processor.py       # Label alignment and preprocessing
├── models/
│   ├── tokenizer.py       # Tokenizer for DeBERTa
│   ├── deberta_ner_bio.py   # BIO labeling approach
│   ├── deberta_ner_simple.py # Simplified labeling approach
│   └── qwen_ner.py         # Qwen instruction-tuning
├── training/
│   ├── trainer.py         # NER trainer with strict/relaxed metrics
│   └── metrics.py         # seqeval-based metrics
├── inference/
│   └── predictor.py       # NER inference with BIO post-processing
├── __init__.py
├── main.py               # Entry point
└── README.md              # This file
```

## 🎯 Key Features

### Data Module
- Load training/validation/test datasets from CSV
- Handle BIO label alignment with subword tokenization
- Map labels to numerical IDs

### Models Module
- **DeBERTa-Large** (355M parameters) with two approaches:
  - BIO labeling (5 classes: O, B-ClinicalImpacts, I-ClinicalImpacts, B-SocialImpacts, I-SocialImpacts)
  - Simplified labeling (3 classes: O, ClinicalImpacts, SocialImpacts)
- **Qwen3.5-9B-Base** (9B parameters) with instruction-tuning and LoRA

### Training Module
- Custom Trainer with strict and relaxed F1 metrics
- seqeval integration for span-level evaluation
- Support for both BIO and simplified labeling schemes

### Inference Module
- Batch prediction for memory efficiency
- BIO post-processing for DeBERTa models
- Confidence score extraction from Qwen generation

## 📊 Expected Results

Based on the original notebooks, we expect to achieve:

### Development Set
| Approach      | Strict F1 | Relaxed F1 |
|---------------|------------|------------|
| Qwen          | 0.2604     | 0.2961    |
| DeBERTa + BIO | 0.4881     | **0.6170**  |
| DeBERTa + Simple | **0.5000** | 0.5873    |

### Test Set
| Approach      | Strict F1 | Relaxed F1 |
|---------------|------------|------------|
| DeBERTa + BIO   | 0.4840     | 0.5640    |
| DeBERTa + Simple | **0.5000** | **0.5830**  |
| Team Mean      | 0.46        | 0.55       |
| Team Median     | **0.48**     | **0.58**    |

## 🚧 Next Steps

1. Complete data, models, and training modules
2. Implement inference utilities
3. Create comprehensive documentation
4. Add unit tests
5. Refactor existing notebooks into modular code

## 📝 Notes

- The simplified labeling approach outperforms BIO on test set, demonstrating better generalization.
- Qwen LLM underperforms transformer-based models for this NER task.
- All training uses bfloat16 for memory efficiency on RTX Pro 6000 Blackwell.

## 🔗 Related Files

- [Task 1 README](../task1_src/README.md) - Reference implementation
- [Refactoring Summary](../REFACTOR_SUMMARY.md) - Overall progress

---

**Last Updated**: 2026-04-20
