import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn import metrics
from sklearn.metrics import confusion_matrix

import warnings
warnings.filterwarnings('ignore')

# ----------------------------
# Load multi-stock dataset
# ----------------------------
data = pd.read_csv('./dataset/stocks_dataset.csv')  # saved earlier from yfinance

# Example: work with Tesla (TSLA). Change to "AAPL" or "GOOG" as needed
ticker = "GOOG"

# Extract only columns for that ticker
cols = [c for c in data.columns if ticker in c] + ["Date"]
df = data[cols].copy()

# Rename columns (remove ticker suffix)
df.columns = [col.replace(f"_{ticker}", "") for col in df.columns]

# ----------------------------
# Feature Engineering
# ----------------------------
# Parse date
df['Date'] = pd.to_datetime(df['Date'])
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['year'] = df['Date'].dt.year
df['is_quarter_end'] = np.where(df['month'] % 3 == 0, 1, 0)

# Features
df['open-close'] = df['Open'] - df['Close']
df['low-high'] = df['Low'] - df['High']
df['target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

features = df[['open-close', 'low-high', 'is_quarter_end']]
target = df['target']

# ----------------------------
# Train/Test split
# ----------------------------
scaler = StandardScaler()
features = scaler.fit_transform(features)

X_train, X_valid, Y_train, Y_valid = train_test_split(
    features, target, test_size=0.1, random_state=2022, shuffle=False
)

# ----------------------------
# Model training & evaluation
# ----------------------------
models = [
    LogisticRegression(),
    SVC(kernel='poly', probability=True),
    XGBClassifier(use_label_encoder=False, eval_metric='logloss')
]

model_names = ["Logistic Regression", "SVC (Poly Kernel)", "XGBoost"]

for model, name in zip(models, model_names):
    model.fit(X_train, Y_train)
    print(f'{name}:')
    print('Training ROC AUC:', metrics.roc_auc_score(Y_train, model.predict_proba(X_train)[:, 1]))
    print('Validation ROC AUC:', metrics.roc_auc_score(Y_valid, model.predict_proba(X_valid)[:, 1]))
    print()

# ----------------------------
# Plot confusion matrices
# ----------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, model, name in zip(axes, models, model_names):
    y_pred = model.predict(X_valid)
    cm = confusion_matrix(Y_valid, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="viridis", ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

plt.tight_layout()
plt.show()
