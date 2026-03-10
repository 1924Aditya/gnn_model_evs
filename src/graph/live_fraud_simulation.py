import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import pandas as pd
import random
import time

# =====================================
# LOAD DATA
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
# FEATURES
# =====================================

x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float)
x = (x - x.mean(0)) / (x.std(0) + 1e-6)

# =====================================
# MODEL
# =====================================

class GraphSAGE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(x.shape[1], 32)
        self.conv2 = SAGEConv(32, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x

model = GraphSAGE()
model.load_state_dict(torch.load("data/graph/gnn_fraud_model.pth"))
model.eval()

# =====================================
# PREDICT ALL SCORES
# =====================================

with torch.no_grad():
    out = model(x, edge_index)
    probs = torch.softmax(out, dim=1)
    fraud_scores = probs[:, 1]

# =====================================
# LIVE SIMULATION
# =====================================

print("\n===== LIVE FRAUD SIMULATION =====\n")

sample_indices = random.sample(range(len(txn_ids)), 20)

for idx in sample_indices:

    txn = txn_ids[idx]
    score = fraud_scores[idx].item()

    if score > 0.8:
        decision = "BLOCK"
    elif score > 0.5:
        decision = "MONITOR"
    else:
        decision = "ALLOW"

    print(
        f"Transaction {txn} | Risk Score: {score:.3f} | Decision: {decision}"
    )

    time.sleep(1)  # simulate live arrival