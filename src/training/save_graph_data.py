import pandas as pd
import torch
import pickle

# Load dataset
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

print("🔄 Rebuilding graph and features...")

# Create node index
txn_ids = df["transaction_id"].tolist()
node_to_idx = {tid: i for i, tid in enumerate(txn_ids)}

# Build edges
edges = []

for col in ["user_id", "device_id", "merchant_id"]:
    groups = df.groupby(col)["transaction_id"].apply(list)

    for txns in groups:
        for i in range(len(txns) - 1):
            u = node_to_idx[txns[i]]
            v = node_to_idx[txns[i + 1]]

            edges.append([u, v])
            edges.append([v, u])

edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# Features
x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float)

# Normalize
mean = x.mean(0)
std = x.std(0)
x = (x - mean) / (std + 1e-6)

# Save clean data
with open("data/graph/transaction_graph.pkl", "wb") as f:
    pickle.dump(edge_index.tolist(), f)

with open("data/graph/txn_features.pkl", "wb") as f:
    pickle.dump(x.tolist(), f)

with open("data/graph/scaler.pkl", "wb") as f:
    pickle.dump((mean.tolist(), std.tolist()), f)

print("✅ Graph + features + scaler saved successfully")