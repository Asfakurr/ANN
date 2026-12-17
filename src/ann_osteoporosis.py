"""Correct reproducible ANN experiment matching the final report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "osteoporosis.csv")
for column in ["Alcohol Consumption", "Medical Conditions", "Medications"]:
    data[column] = data[column].fillna("None")

X = data.drop(columns=["Osteoporosis", "Id"])
y = data["Osteoporosis"]
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

numeric = ["Age"]
categorical = [c for c in X.columns if c not in numeric]
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical)
])
X_train_p = preprocessor.fit_transform(X_train)
X_val_p = preprocessor.transform(X_val)
X_test_p = preprocessor.transform(X_test)

def train_epochs(Xp, yp, hidden_layers, epochs):
    model = MLPClassifier(hidden_layer_sizes=hidden_layers, activation="relu", solver="adam",
                          alpha=1e-4, batch_size=32, learning_rate_init=0.001,
                          max_iter=1, shuffle=True, random_state=SEED)
    for _ in range(epochs):
        model.partial_fit(Xp, yp, classes=np.array([0, 1]))
    return model

architectures = [(8,), (16, 8), (32, 16), (64, 32)]
selection = []
for architecture in architectures:
    model = MLPClassifier(hidden_layer_sizes=architecture, activation="relu", solver="adam",
                          alpha=1e-4, batch_size=32, learning_rate_init=0.001,
                          max_iter=1, shuffle=True, random_state=SEED)
    val_losses = []
    for _ in range(100):
        model.partial_fit(X_train_p, y_train, classes=np.array([0, 1]))
        val_losses.append(log_loss(y_val, model.predict_proba(X_val_p)[:, 1]))
    best_epoch = int(np.argmin(val_losses)) + 1
    selected = train_epochs(X_train_p, y_train, architecture, best_epoch)
    pred = selected.predict(X_val_p)
    prob = selected.predict_proba(X_val_p)[:, 1]
    selection.append({"architecture": "-".join(map(str, architecture)), "best_epoch": best_epoch,
                      "accuracy": accuracy_score(y_val, pred), "f1": f1_score(y_val, pred),
                      "auc": roc_auc_score(y_val, prob)})

selection_df = pd.DataFrame(selection)
best = selection_df.sort_values(["accuracy", "f1", "auc"], ascending=False).iloc[0]
architecture = tuple(int(x) for x in best["architecture"].split("-"))
best_epoch = int(best["best_epoch"])

X_dev = pd.concat([X_train, X_val])
y_dev = pd.concat([y_train, y_val])
final_preprocessor = clone(preprocessor)
X_dev_p = final_preprocessor.fit_transform(X_dev)
X_test_final = final_preprocessor.transform(X_test)
final_model = train_epochs(X_dev_p, y_dev, architecture, best_epoch)

test_pred = final_model.predict(X_test_final)
test_prob = final_model.predict_proba(X_test_final)[:, 1]
metrics = {"accuracy": accuracy_score(y_test, test_pred), "precision": precision_score(y_test, test_pred),
           "recall": recall_score(y_test, test_pred), "f1": f1_score(y_test, test_pred),
           "auc": roc_auc_score(y_test, test_prob)}

print("Architecture:", architecture)
print("Epoch:", best_epoch)
print(metrics)
print(confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred, digits=4))

with open(ROOT / "outputs.json", "w") as f:
    json.dump({"architecture_selection": selection, "selected_architecture": list(architecture),
               "selected_epochs": best_epoch, "test_metrics": metrics,
               "confusion_matrix": confusion_matrix(y_test, test_pred).tolist()}, f, indent=2)
