import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
data = pd.read_csv("data/osteoporosis.csv")

for c in ["Alcohol Consumption", "Medical Conditions", "Medications"]:
    data[c] = data[c].fillna("None")

X = data.drop(columns=["Osteoporosis", "Id"])
y = data["Osteoporosis"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

numeric = ["Age"]
categorical = [c for c in X.columns if c not in numeric]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical)
])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

def train_epochs(hidden_layers, epochs):
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=SEED,
    )
    for _ in range(epochs):
        model.partial_fit(X_train, y_train, classes=np.array([0, 1]))
    return model

architectures = [(8,), (16, 8), (32, 16), (64, 32)]
best = None

for architecture in architectures:
    model = MLPClassifier(
        hidden_layer_sizes=architecture,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=SEED,
    )
    val_losses = []
    from sklearn.metrics import log_loss
    for epoch in range(100):
        model.partial_fit(X_train, y_train, classes=np.array([0, 1]))
        val_losses.append(log_loss(y_val, model.predict_proba(X_val)[:, 1]))

    epoch = int(np.argmin(val_losses)) + 1
    selected = train_epochs(architecture, epoch)
    pred = selected.predict(X_val)
    prob = selected.predict_proba(X_val)[:, 1]
    score = (
        accuracy_score(y_val, pred),
        f1_score(y_val, pred),
        roc_auc_score(y_val, prob)
    )
    if best is None or score > best[0]:
        best = (score, architecture, epoch)

_, architecture, epoch = best

X_dev, X_holdout = X_train, X_test
# The preprocessing transformer above was fit on the original training partition.
# For the final fit, refit it on the combined development data in the notebook.
final = train_epochs(architecture, epoch)
pred = final.predict(X_holdout)
prob = final.predict_proba(X_holdout)[:, 1]

print("Architecture:", architecture)
print("Epoch:", epoch)
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("F1:", f1_score(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, prob))
