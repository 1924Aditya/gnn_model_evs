import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
import pandas as pd
import random

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

# =====================================
# LOAD DATASET
# =====================================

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

# =====================================
# BUILD TRANSACTION GRAPH
# =====================================

txn_ids = df["transaction_id"].tolist()
node_to_idx = {tid: i for i, tid in enumerate(txn_ids)}

edges = []

for col in ["user_id", "device_id", "merchant_id"]:

    groups = df.groupby(col)["transaction_id"].apply(list)

    for txns in groups:
        for i in range(len(txns)-1):
            u = node_to_idx[txns[i]]
            v = node_to_idx[txns[i+1]]

            edges.append([u, v])
            edges.append([v, u])

edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# =====================================
# FEATURES + LABELS
# =====================================

x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float)
y = torch.tensor(df["is_fraud"].values, dtype=torch.long)

# Normalize features
x = (x - x.mean(0)) / (x.std(0) + 1e-6)

data = Data(x=x, edge_index=edge_index, y=y)

# =====================================
# CLASS WEIGHTS (HANDLE IMBALANCE)
# =====================================

fraud_count = (y == 1).sum().item()
normal_count = (y == 0).sum().item()

total = fraud_count + normal_count

weight_fraud = total / (2 * fraud_count)
weight_normal = total / (2 * normal_count)

class_weights = torch.tensor([weight_normal, weight_fraud], dtype=torch.float)

print("\nClass Weights:", class_weights)

# =====================================
# TRAIN TEST SPLIT
# =====================================

indices = list(range(len(txn_ids)))
random.shuffle(indices)

split = int(0.8 * len(indices))

train_idx = indices[:split]
test_idx = indices[split:]

train_mask = torch.zeros(len(txn_ids), dtype=torch.bool)
test_mask = torch.zeros(len(txn_ids), dtype=torch.bool)

train_mask[train_idx] = True
test_mask[test_idx] = True

# =====================================
# MODEL
# =====================================

class GraphSAGE(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = SAGEConv(x.shape[1], 64)
        self.conv2 = SAGEConv(64, 2)

    def forward(self, x, edge_index):

        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)

        return x


model = GraphSAGE()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# =====================================
# TRAIN
# =====================================

print("\nTraining started...\n")

for epoch in range(1, 41):

    model.train()

    optimizer.zero_grad()

    out = model(data.x, data.edge_index)

    loss = F.cross_entropy(
        out[train_mask],
        y[train_mask],
        weight=class_weights
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

    model.eval()

    with torch.no_grad():

        pred = out[test_mask].argmax(1)

        acc = (pred == y[test_mask]).float().mean()

    print(f"Epoch {epoch} | Loss {loss:.4f} | Test Acc {acc:.4f}")

print("\nTraining finished.")

# =====================================
# FINAL EVALUATION
# =====================================

model.eval()

with torch.no_grad():

    out = model(data.x, data.edge_index)

    pred = out[test_mask].argmax(dim=1)

    y_true = y[test_mask].cpu().numpy()
    y_pred = pred.cpu().numpy()

    probs = torch.softmax(out[test_mask], dim=1)
    y_prob = probs[:,1].cpu().numpy()

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

cm = confusion_matrix(y_true, y_pred)
auc = roc_auc_score(y_true, y_prob)

print("\n===== FINAL METRICS =====")

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", auc)

print("\nConfusion Matrix:")

print(cm)

# =====================================
# DECISION ENGINE
# =====================================

model.eval()

with torch.no_grad():

    out = model(data.x, data.edge_index)

    probs = torch.softmax(out, dim=1)

    fraud_scores = probs[:,1]

print("\n===== SAMPLE DECISIONS =====")

for i in range(20):

    score = fraud_scores[i].item()

    if score > 0.6:
        decision = "BLOCK"

    elif score > 0.35:
        decision = "MONITOR"

    else:
        decision = "ALLOW"

    print(f"Txn {i} | Score: {score:.3f} | Decision: {decision}")

# =====================================
# SAVE MODEL
# =====================================

torch.save(model.state_dict(), "data/graph/gnn_fraud_model.pth")

print("\nModel saved successfully.")
# =====================================
# SAVE SCALER (IMPORTANT FOR INFERENCE)
# =====================================

import pickle

mean = data.x.mean(0)
std = data.x.std(0)

with open("data/graph/scaler.pkl", "wb") as f:
    pickle.dump((mean, std), f)

print("Scaler saved successfully.")