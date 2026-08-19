"""
Explainability for individual GNN predictions.

Two complementary techniques, both dependency-free (no SHAP/GNNExplainer
package required, which keeps the Windows install surface small):

1. Feature saliency (gradient x input): which of THIS node's own
   features pushed the prediction toward fraud.
2. Neighbor ablation: for each neighbor of the node, remove that
   neighbor's edge and re-run the forward pass. The drop in fraud
   probability tells you how much that neighbor was contributing --
   i.e. which connected accounts/merchants are driving the flag.
"""

import pickle
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from model import FraudGNN


def load_artifacts(model_path="models/fraud_gnn.pt", graph_path="models/gnn_graph.pkl"):
    with open(graph_path, "rb") as f:
        artifacts = pickle.load(f)

    graph = artifacts["graph"]
    model = FraudGNN(
        input_dim=artifacts["x_normalized"].shape[1],
        hidden_dim=artifacts["hidden_dim"],
        dropout=artifacts["dropout"],
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, graph, artifacts


def feature_saliency(model, x_t, edge_index_t, node_idx, feature_names, top_k=5):
    x_t = x_t.clone().requires_grad_(True)
    logits = model(x_t, edge_index_t)
    proba_fraud = F.softmax(logits, dim=1)[node_idx, 1]
    proba_fraud.backward()

    grad = x_t.grad[node_idx].detach().numpy()
    contribution = grad * x_t[node_idx].detach().numpy()  # gradient x input

    order = np.argsort(-np.abs(contribution))[:top_k]
    return [
        {"feature": feature_names[i], "contribution": float(contribution[i])}
        for i in order
    ]


def neighbor_importance(model, x_t, edge_index, node_idx, node_ids, top_k=5):
    """Ablate each incoming edge to node_idx one at a time; importance =
    drop in predicted fraud probability when that neighbor is removed."""
    with torch.no_grad():
        base_logits = model(x_t, torch.tensor(edge_index, dtype=torch.long))
        base_proba = F.softmax(base_logits, dim=1)[node_idx, 1].item()

    # neighbors = source nodes of edges pointing INTO node_idx
    mask = edge_index[1] == node_idx
    neighbor_node_indices = np.unique(edge_index[0][mask])

    importances = []
    for neighbor_idx in neighbor_node_indices:
        # remove all edges between neighbor_idx and node_idx (both directions)
        keep = ~(
            ((edge_index[0] == neighbor_idx) & (edge_index[1] == node_idx)) |
            ((edge_index[0] == node_idx) & (edge_index[1] == neighbor_idx))
        )
        ablated_edge_index = edge_index[:, keep]

        with torch.no_grad():
            logits = model(x_t, torch.tensor(ablated_edge_index, dtype=torch.long))
            proba = F.softmax(logits, dim=1)[node_idx, 1].item()

        importances.append({
            "neighbor_id": node_ids[neighbor_idx],
            "probability_drop_if_removed": round(base_proba - proba, 4),
        })

    importances.sort(key=lambda d: -d["probability_drop_if_removed"])
    return base_proba, importances[:top_k]


def explain_node(entity_id: str, top_k_features=5, top_k_neighbors=5):
    model, graph, artifacts = load_artifacts()

    if entity_id not in graph.node_ids:
        raise ValueError(f"'{entity_id}' not found in graph nodes")

    node_idx = graph.node_ids.index(entity_id)
    x_t = torch.tensor(artifacts["x_normalized"], dtype=torch.float32)
    edge_index = graph.edge_index
    edge_index_t = torch.tensor(edge_index, dtype=torch.long)

    with torch.no_grad():
        logits = model(x_t, edge_index_t)
        proba = F.softmax(logits, dim=1)[node_idx, 1].item()
        pred = int(logits[node_idx].argmax().item())

    top_features = feature_saliency(model, x_t, edge_index_t, node_idx, graph.feature_names, top_k_features)
    base_proba, top_neighbors = neighbor_importance(model, x_t, edge_index, node_idx, graph.node_ids, top_k_neighbors)

    return {
        "entity_id": entity_id,
        "fraud_probability": round(proba, 4),
        "predicted_label": "FRAUD" if pred == 1 else "LEGITIMATE",
        "top_contributing_features": top_features,
        "top_contributing_neighbors": top_neighbors,
    }


if __name__ == "__main__":
    import sys as _sys
    from graph_builder import GraphData  # noqa: F401 (needed for pickle load)

    model, graph, _ = load_artifacts()
    # pick a fraud-labeled customer node as a demo example
    fraud_idx = np.where(graph.y == 1)[0]
    demo_id = graph.node_ids[fraud_idx[0]] if len(fraud_idx) else graph.node_ids[0]

    result = explain_node(demo_id)
    print(f"\nExplanation for {result['entity_id']}")
    print(f"Predicted: {result['predicted_label']} (fraud probability: {result['fraud_probability']:.2%})")
    print("\nTop contributing features:")
    for f in result["top_contributing_features"]:
        direction = "increases" if f["contribution"] > 0 else "decreases"
        print(f"  - {f['feature']}: {direction} fraud score ({f['contribution']:+.4f})")
    print("\nTop contributing neighbors:")
    for n in result["top_contributing_neighbors"]:
        print(f"  - {n['neighbor_id']}: removing this connection drops fraud probability by "
              f"{n['probability_drop_if_removed']:.2%}")
