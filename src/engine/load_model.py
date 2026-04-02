import torch
import pickle
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


# SAME MODEL ARCHITECTURE (MUST MATCH TRAINING)
class GraphSAGE(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, 64)
        self.conv2 = SAGEConv(64, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x


def load_system():
    print("🔄 Loading system...")

    # Load graph edges
    with open("data/graph/transaction_graph.pkl", "rb") as f:
        edge_index = pickle.load(f)

    # Load node features
    with open("data/graph/txn_features.pkl", "rb") as f:
        x = torch.tensor(pickle.load(f), dtype=torch.float)

    # Load scaler
    with open("data/graph/scaler.pkl", "rb") as f:
        mean, std = pickle.load(f)
        mean = torch.tensor(mean, dtype=torch.float)
        std = torch.tensor(std, dtype=torch.float)

    # Convert to tensors if needed
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float)

    if not isinstance(edge_index, torch.Tensor):
        edge_index = torch.tensor(edge_index, dtype=torch.long)

    # Load model
    model = GraphSAGE(input_dim=x.shape[1])
    model.load_state_dict(torch.load("data/graph/gnn_fraud_model.pth"))
    model.eval()

    print("✅ Model loaded")
    print(f"📊 Nodes: {x.shape[0]}, Features: {x.shape[1]}")
    print(f"🔗 Edges: {edge_index.shape[1]}")

    return model, x, edge_index, mean, std