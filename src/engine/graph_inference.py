import torch


def run_inference(model, x_existing, edge_index, new_node_features,
                  user_id, merchant_id, device_id,
                  user_map, merchant_map, device_map):

    # Step 1: Add new node
    new_node_features = new_node_features.unsqueeze(0)
    x_updated = torch.cat([x_existing, new_node_features], dim=0)

    new_node_idx = x_updated.shape[0] - 1

    new_edges = []

    # Step 2: Connect to similar nodes

    # USER connections
    if user_id in user_map:
        for idx in user_map[user_id][:5]:  # limit connections
            new_edges.append([new_node_idx, idx])
            new_edges.append([idx, new_node_idx])

    # MERCHANT connections
    if merchant_id in merchant_map:
        for idx in merchant_map[merchant_id][:5]:
            new_edges.append([new_node_idx, idx])
            new_edges.append([idx, new_node_idx])

    # DEVICE connections
    if device_id in device_map:
        for idx in device_map[device_id][:5]:
            new_edges.append([new_node_idx, idx])
            new_edges.append([idx, new_node_idx])

    # Step 3: Combine edges
    if new_edges:
        new_edges_tensor = torch.tensor(new_edges, dtype=torch.long).t()
        edge_index_updated = torch.cat([edge_index, new_edges_tensor], dim=1)
    else:
        edge_index_updated = edge_index

    # Step 4: Run model
    with torch.no_grad():
        out = model(x_updated, edge_index_updated)
        probs = torch.softmax(out, dim=1)

    fraud_score = probs[new_node_idx][1].item()

    return fraud_score