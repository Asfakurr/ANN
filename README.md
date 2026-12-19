# ANN for Osteoporosis Pattern Classification

**CSE 4101 — Artificial Intelligence**  
**Varendra University**  
**Student ID:** 232311223  
**Student:** Asfakur Rohman

This repository contains the implementation, figures, notebook, and IEEE-format paper source for the Artificial Neural Network assignment on osteoporosis pattern classification.

## Problem

Binary classification of osteoporosis using the public **Lifestyle Factors Influencing Osteoporosis** dataset attributed to Amit Kulkarni.

**Dataset source:**  
https://www.kaggle.com/datasets/amitvkulkarni/lifestyle-factors-influencing-osteoporosis

The repository intentionally does not redistribute the original public dataset. Download the CSV from the source above and save it locally as:

```text
data/osteoporosis.csv
```

## Experimental protocol

- Dataset: 1,958 records, 16 columns.
- Drop `Id` because it is an identifier.
- Map blank values in `Alcohol Consumption`, `Medical Conditions`, and `Medications` to `None`.
- Stratified 70/15/15 train/validation/test split with random seed 42.
- Fit preprocessing on training data during architecture selection.
- Standardize `Age` and one-hot encode categorical variables.
- Compare ANN configurations: `(8,)`, `(16, 8)`, `(32, 16)`, `(64, 32)`.
- Select architecture and epoch using validation data only.
- Refit the selected ANN on train + validation data.
- Evaluate once on the independent test set.
- Fit the logistic-regression baseline on train + validation for the final comparison.

## Selected model

```text
29 encoded inputs -> 8 ReLU hidden neurons -> 1 binary output
```

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- L2 coefficient: 0.0001
- Selected epoch: 78
- Random seed: 42

## Independent test result

| Metric | ANN | Logistic Baseline |
|---|---:|---:|
| Accuracy | 79.25% | 78.91% |
| Precision | 86.44% | 85.71% |
| Recall | 69.39% | 69.39% |
| F1-score | 76.98% | 76.69% |
| ROC-AUC | 0.858 | 0.852 |

Confusion matrix:

```text
[[131, 16],
 [ 45,102]]
```

## Repository structure

```text
.
├── 232311223_Asfakur_Rohman_ANN_Code.ipynb
├── 232311223_Asfakur_Rohman_ANN_Paper.tex
├── Figures/
│   ├── age_distribution.png
│   ├── architecture.png
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── learning_curves.png
│   ├── preprocessing_flow.png
│   └── roc_curve.png
├── data/
│   └── README.md
├── src/
│   └── ann_osteoporosis.py
├── requirements.txt
└── .gitignore
```

## Running the implementation

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the dataset at `data/osteoporosis.csv`, then run:

```bash
python src/ann_osteoporosis.py
```

The script generates the seven figures under `Figures/` and writes the experiment summary to `outputs.json`.

To run the notebook:

```bash
jupyter notebook 232311223_Asfakur_Rohman_ANN_Code.ipynb
```

## Submission files

The assignment submission names are:

```text
232311223_Asfakur_Rohman_ANN_Paper.pdf
232311223_Asfakur_Rohman_ANN_Code.ipynb
232311223_Asfakur_Rohman_ANN_Supplementary.zip
```

The PDF is the compiled six-page IEEE conference-format paper. The `.tex` source and figures are maintained in this repository for reproducibility.

## Academic scope

This project is an academic pattern-classification experiment. The model is **not a clinical diagnostic system** and has not been externally validated on an independent clinical population.
