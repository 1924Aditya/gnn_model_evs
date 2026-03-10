import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import pandas as pd
import networkx as nx
from pyvis.network import Network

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
# BUILD TRANSACTION GRAPH FOR MODEL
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
# PREDICT RISK SCORES
# =====================================

with torch.no_grad():
    out = model(x, edge_index)
    probs = torch.softmax(out, dim=1)
    fraud_scores = probs[:, 1]

# =====================================
# USER-MERCHANT GRAPH
# =====================================

G = nx.Graph()

# sample for performance
sample_df = df.head(400)

for i, row in sample_df.iterrows():

    user = f"user_{row['user_id']}"
    merchant = f"merchant_{row['merchant_id']}"
    txn = row["transaction_id"]

    score = fraud_scores[i].item()

    # decision + color
    if score > 0.8:
        color = "red"
        decision = "BLOCK"
        reason = "High risk score + suspicious behaviour pattern"
    elif score > 0.5:
        color = "blue"
        decision = "MONITOR"
        reason = "Moderate anomaly detected"
    else:
        color = "green"
        decision = "ALLOW"
        reason = "Normal behaviour"

    # add nodes
    G.add_node(user, color="#3498db", label="USER")
    G.add_node(merchant, color="#9b59b6", label="MERCHANT")

    # transaction as EDGE
    G.add_edge(
        user,
        merchant,
        color=color,
        title=f"""
Transaction: {txn}<br>
Risk Score: {score:.3f}<br>
Decision: {decision}<br>
Reason: {reason}
"""
    )

# =====================================
# PYVIS VISUALIZATION
# =====================================

net = Network(
    height="800px",
    width="100%",
    bgcolor="#111111",
    font_color="white"
)

for node, data in G.nodes(data=True):

    net.add_node(
        node,
        label=data["label"],
        color=data["color"],
        size=20
    )

for u, v, data in G.edges(data=True):

    net.add_edge(
        u,
        v,
        color=data["color"],
        title=data["title"],
        width=3
    )

net.set_options("""
var options = {
  "physics": {
    "barnesHut": {
      "gravitationalConstant": -12000,
      "springLength": 140
    }
  }
}
""")

net.write_html("visualizations/user_merchant_fraud_graph.html")

print("User-Merchant fraud graph created.")