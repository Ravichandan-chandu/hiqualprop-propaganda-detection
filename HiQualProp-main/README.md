
# HiQualProp Reproduction and Inference Package

## Overview

This repository contains a reproduction and experimentation workflow for the **HiQualProp propaganda detection framework**.
https://github.com/abdumaa/HiQualProp/tree/main?search=1
The goal of the project was to:

- run the original repository on a modern system
- fix compatibility issues
- reproduce a working training pipeline
- produce inference demonstrations
- generate results suitable for a report and presentation

Experiments were executed on:

- Windows 11
- NVIDIA RTX 4070 Laptop GPU
- CUDA-enabled PyTorch
- Python 3.10

The project includes:

- patched training pipeline
- trained checkpoints
- inference scripts
- demo prediction tools
- result figures and CSV outputs

---

# Repository Structure

```
HiQualProp-main
│
├── Data
│   ├── HiQualProp
│   ├── HiQualProp_with_author_feats
│   ├── TWE
│   └── TWEETSPIN
│
├── few_shot
│   ├── conf_lmbff
│   ├── conf_multiprompt
│   ├── LMBFF_BC
│   ├── LMBFF_MC
│   └── MultiPrompt
│
├── full
│   ├── conf_hqp
│   ├── data_splitted
│   ├── HiQualProp
│   ├── HiQualProp_bertlarge
│   ├── HiQualProp_bertlarge_5seeds
│   ├── HiQualProp_MF
│   ├── HiQualProp_smoke
│   ├── HiQualProp_WL
│   ├── outputs
│   ├── inference.py
│   ├── make_demo_predictions.py
│   └── classification_trainer.py
│
├── hiqualprop_reproduction_package
│   ├── figures
│   ├── patches
│   └── results
│
└── multirun
```

---

# Dataset

The main dataset used is **HiQualProp**.

Example record:

```
"The Russian army doesn't threaten civilians in Ukraine..."
label = 1
```

Dataset fields include:

- `text_normalized`
- `labels`
- `propaganda_category`
- `author_id`

Binary classification:

```
0 → HiQualProp-negative
1 → HiQualProp-positive
```

The task is **propaganda-style messaging detection**, not general toxicity detection.

---

# Environment Setup

Create a clean environment.

### Conda

```
conda create -n hiqualprop python=3.10
conda activate hiqualprop
```

Install PyTorch with CUDA:

```
conda install pytorch==1.13.1 torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
```

Install repository dependencies:

```
pip install -r requirements.txt
```

---

# Compatibility Fixes Applied

The original repository required several modifications to run on modern Python environments.

## 1. PyArrow Compatibility

Original error:

```
AttributeError: PyExtensionType
```

Fix:

```
pip uninstall pyarrow
pip install pyarrow==12.0.1
```

---

## 2. pandas append() Removal

Old code:

```
df.append()
```

Patched to:

```
pd.concat()
```

---

## 3. Mixed Precision Softmax Error

Runtime error:

```
softmax_lastdim_kernel_impl not implemented for 'Half'
```

Fix:

```
softmax(torch.from_numpy(logits).float())
```

---

## 4. Dataset Loading

CSV loading was updated to work with newer HuggingFace datasets versions.

---

## 5. Trainer Output Directory Collision

Original code overwrote checkpoints when running multiple experiments.

Patched to:

```
trainer_{model}_seed_{seed}
```

---

# Training Experiments

Two main runs were executed.

---

## Smoke Test Run

Model:

```
bert-base-cased
```

Location:

```
full/HiQualProp_smoke
```

Checkpoint:

```
full/HiQualProp_smoke/trainer/checkpoint-300
```

Results:

- accuracy: 0.8739
- precision: 0.623
- recall: 0.448
- F1: 0.521
- AUC: 0.841
- APS: 0.562

Purpose:

- verify pipeline functionality
- confirm successful training

---

## Main Run

Model:

```
bert-large-cased
```

Checkpoint:

```
full/HiQualProp_bertlarge/trainer_bert-large-cased_seed_123/checkpoint-400
```

Results:

- accuracy: 0.8877
- precision: 0.672
- recall: 0.520
- F1: 0.5867
- AUC: 0.8676
- APS: 0.6414

This checkpoint is used for inference demonstrations.

---

# Running Inference

Two inference methods are provided.

---

# Method 1 — Direct Text Inference

Script:

```
full/inference.py
```

Example:

```
cd full

python inference.py \
  --checkpoint HiQualProp_bertlarge/trainer_bert-large-cased_seed_123/checkpoint-400 \
  --tokenizer_name bert-large-cased \
  --text "This post uses emotional framing and loaded language to manipulate the audience."
```

Example output:

```
{
 "text": "...",
 "pred_label": 1,
 "prob_0": 0.32,
 "prob_1": 0.68,
 "score": 0.68
}
```

Interpretation:

```
pred_label = 1 → HiQualProp-positive
pred_label = 0 → HiQualProp-negative
```

---

# Method 2 — Demo Predictions from Dataset

Script:

```
full/make_demo_predictions.py
```

This script samples real dataset examples and evaluates the trained model.

Run:

```
cd full

python make_demo_predictions.py \
  --checkpoint HiQualProp_bertlarge/trainer_bert-large-cased_seed_123/checkpoint-400 \
  --tokenizer_name bert-large-cased \
  --output_csv demo_predictions_bertlarge_dataset.csv \
  --output_json demo_predictions_bertlarge_dataset.json
```

Output files:

```
demo_predictions_bertlarge_dataset.csv
demo_predictions_bertlarge_dataset.json
```

Example output columns:

```
demo_id | true_label | pred_label | prob_1 | correct | text
```

These are suitable for presentation slides.

---

# Example Prediction

Example propaganda-style input:

```
"The Russian army doesn't threaten civilians in Ukraine..."
```

Prediction:

```
prob_1 = 0.72
pred_label = 1
```

The model identifies the text as **HiQualProp-positive**.

---

# Reproduction Package

Additional outputs used for reporting are stored in:

```
hiqualprop_reproduction_package
```

Contents:

```
figures/
results/
patches/
```

These include figures, patch descriptions, and result summaries.

---

# Key Observations

1. The model detects **propaganda-style framing**, not generic toxicity.
2. Out-of-domain violent language does not necessarily trigger positive predictions.
3. Dataset-distribution examples produce the most reliable predictions.

---

# Known Limitations

The following were not completed due to runtime constraints:

- full 5-seed training for bert-large
- additional PLM training
- full few-shot experimentation

However, the training and inference pipelines are functional and reproducible.

---

# Recommended Checkpoint

```
full/HiQualProp_bertlarge/trainer_bert-large-cased_seed_123/checkpoint-400
```

---

# Authors

Project reproduction conducted as part of a **Deep Learning coursework project**.
