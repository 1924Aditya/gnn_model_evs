import torch
import pandas as pd
import pickle
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from engine.load_model import GraphSAGE

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("data/raw/fraud_dataset.csv")

FEATURE_COLUMNS = [
    "amount",
    "session_duration",
    "authentication_attempts",
    "transaction_velocity",
    "failed_transaction_count",
    "otp_request_frequency",
    "unusual_device_flag",
    "unusual_ip_flag",
    "unusual_location_flag",
    "unusual_transaction_amount_flag"
]

x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float)
y = torch.tensor(df["is_fraud"].values, dtype=torch.long)

# =========================
# LOAD SCALER
# =========================

with open("data/graph/scaler.pkl", "rb") as f:
    mean, std = pickle.load(f)

mean = torch.tensor(mean, dtype=torch.float)
std = torch.tensor(std, dtype=torch.float)

x = (x - mean) / (std + 1e-6)

# =========================
# LOAD GRAPH
# =========================

with open("data/graph/transaction_graph.pkl", "rb") as f:
    edge_index = torch.tensor(pickle.load(f), dtype=torch.long)

# =========================
# LOAD MODEL
# =========================

model = GraphSAGE(input_dim=x.shape[1])
model.load_state_dict(torch.load("data/graph/gnn_fraud_model.pth"))
model.eval()

# =========================
# INFERENCE
# =========================

with torch.no_grad():
    out = model(x, edge_index)
    probs = torch.softmax(out, dim=1)
    preds = probs.argmax(dim=1)

y_true = y.numpy()
y_pred = preds.numpy()

# =========================
# METRICS
# =========================

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

# =========================
# PRINT RESULTS
# =========================

print("\n===== MODEL PERFORMANCE =====")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)