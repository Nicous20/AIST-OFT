# Parameter-efficient Finetuning with OFT (Orthogonal Fine-Tuning)

This repository contains the code and results for the Mini-Project: **Parameter-efficient Finetuning for Pretrained Foundation Models**.

## Overview

The goal of this project is to use Orthogonal Fine-Tuning (OFT) to adapt a pretrained foundation model to a downstream task. Due to computational constraints (CPU environment), we utilized `distilbert-base-uncased` and fine-tuned it on the SST-2 sentiment analysis dataset.

- **Method:** Orthogonal Fine-Tuning (OFT) via Hugging Face `peft` library
- **Model:** `distilbert-base-uncased`
- **Dataset:** SST-2 (Stanford Sentiment Treebank)
- **Trainable Parameters:** 1,029,890 (1.51% of total)

## Repository Structure

```
.
├── code/
│   └── train_oft.py       # Main training script using Hugging Face PEFT
├── figures/
│   ├── training_curves.png # Loss and accuracy plots
│   └── val_accuracy.png    # Validation accuracy over epochs
├── results/
│   └── results.json       # Detailed training logs and metrics
└── report/
    └── Project_Report.md  # 3-page project report summarizing findings
```

## Results Summary

| Metric | Pre-finetune (Base Model) | Post-finetune (OFT) | Improvement |
| :--- | :--- | :--- | :--- |
| **Validation Accuracy** | 52.20% | **85.60%** | **+33.40%** |

By updating only 1.51% of the model parameters, the model successfully learned the downstream task, demonstrating the efficiency and effectiveness of the OFT method.

## Run Script

1. Install dependencies:
   ```bash
   pip install torch transformers peft datasets scikit-learn matplotlib
   ```

2. Run the training script:
   ```bash
   python code/train_oft.py
   ```
