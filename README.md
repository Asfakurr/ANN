# ANN for Osteoporosis Pattern Classification

CSE 4101 Artificial Intelligence assignment — Varendra University.

## Problem
Binary pattern classification of osteoporosis using the supplied 1,958-record Lifestyle Factors Influencing Osteoporosis dataset.

Dataset source:
https://www.kaggle.com/datasets/amitvkulkarni/lifestyle-factors-influencing-osteoporosis

## Experimental protocol
- Drop `Id`.
- Map blank categorical values in `Alcohol Consumption`, `Medical Conditions`, and `Medications` to `None`.
- Stratified 70/15/15 train/validation/test split, random seed 42.
- Fit preprocessing on training data only.
- Standardize `Age`; one-hot encode categorical variables.
- Compare ANN configurations: (8,), (16,8), (32,16), (64,32).
- Select architecture and epoch using validation data only.
- Refit the selected ANN on train + validation data.
- Evaluate once on the independent test set.

## Selected model
29 encoded inputs -> 8 ReLU hidden neurons -> 1 binary output.
Adam, learning rate 0.001, batch size 32, L2 coefficient 0.0001, selected epoch 78.

## Independent test result
Accuracy 79.25%, precision 86.44%, recall 69.39%, F1 76.98%, ROC-AUC 0.858.

The assignment paper is six pages in IEEE conference format. The generated notebook and PDF are delivered separately with the assignment files.
