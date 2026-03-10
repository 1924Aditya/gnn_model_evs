import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import pandas as pd
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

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

labels = torch.tensor(df["is_fraud"].values)

# =====================================
# MODEL
# =====================================

class GraphSAGE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(x.shape[1], 32)
        self.conv2 = SAGEConv(32, 2)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        out = self.conv2(h, edge_index)
        return out, h   # return embeddings

model = GraphSAGE()
model.load_state_dict(torch.load("data/graph/gnn_fraud_model.pth"))
model.eval()

# =====================================
# EXTRACT EMBEDDINGS
# =====================================

with torch.no_grad():
    _, embeddings = model(x, edge_index)

embeddings = embeddings.numpy()

print("Embeddings shape:", embeddings.shape)

# =====================================
# TSNE REDUCTION
# =====================================

print("Running t-SNE... (this may take time)")

tsne = TSNE(n_components=2, random_state=42)
emb_2d = tsne.fit_transform(embeddings)

# =====================================
# PLOT
# =====================================

plt.figure(figsize=(10,8))

fraud = labels.numpy() == 1
normal = labels.numpy() == 0

plt.scatter(
    emb_2d[normal,0],
    emb_2d[normal,1],
    s=5,
    label="Normal",
    alpha=0.6
)

plt.scatter(
    emb_2d[fraud,0],
    emb_2d[fraud,1],
    s=8,
    label="Fraud",
    alpha=0.8
)

plt.title("GNN Embedding Space (Behaviour Map)")
plt.legend()
plt.show()