"""
Trains the GraphSAGE fraud detection model on the entity graph.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).parent))
from preprocessing import load_raw, clean
from graph_builder import build_graph, make_masks, GraphData
from model import FraudGNN
from evaluate import print_report


def prepare_graph_dataframe(raw_path="data/raw/transactions.csv"):
    """graph_builder needs is_night / is_near_threshold columns which
    preprocessing.engineer_features also creates -- but that function
    one-hot-encodes categoricals, which we don't want for entity
    aggregation. So we recompute just the minimal derived columns here."""
    df = clean(load_raw(raw_path))
    df["hour"] = df["transaction_time"].dt.hour
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)
    df["is_near_threshold"] = df["amount"].apply(lambda a: 1 if 9000 <= a < 10000 else 0)
    return df


def train(
    hidden_dim=64,
    lr=0.005,
    weight_decay=5e-4,
    epochs=200,
    patience=25,
    dropout=0.3,
    seed=42,
    raw_path="data/raw/transactions.csv",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = prepare_graph_dataframe(raw_path)
    graph: GraphData = build_graph(df)
    train_mask, val_mask, test_mask = make_masks(graph, seed=seed)

    print(f"Nodes: {len(graph.node_ids):,} | Edges: {graph.edge_index.shape[1]:,} | "
          f"Feature dim: {graph.x.shape[1]}")
    print(f"Train/Val/Test labeled nodes: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}")

    # normalize features (fit on train nodes only to avoid leakage)
    x = graph.x.copy()
    mean = x[train_mask].mean(axis=0, keepdims=True)
    std = x[train_mask].std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    x = (x - mean) / std
    x = np.clip(x, -5.0, 5.0)  # guard against outlier nodes blowing up the first few epochs

    x_t = torch.tensor(x, dtype=torch.float32)
    edge_index_t = torch.tensor(graph.edge_index, dtype=torch.long)
    y_t = torch.tensor(np.clip(graph.y, 0, None), dtype=torch.long)  # -1 -> 0, masked out anyway

    train_mask_t = torch.tensor(train_mask)
    val_mask_t = torch.tensor(val_mask)
    test_mask_t = torch.tensor(test_mask)

    # class weights to counter fraud-class imbalance among labeled train nodes
    y_train_np = graph.y[train_mask]
    n_pos = max((y_train_np == 1).sum(), 1)
    n_neg = max((y_train_np == 0).sum(), 1)
    class_weights = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32)
    print(f"Class weights [legit, fraud]: {class_weights.tolist()}")

    model = FraudGNN(input_dim=x_t.shape[1], hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    from sklearn.metrics import f1_score

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_t, edge_index_t)
        loss = F.cross_entropy(logits[train_mask_t], y_t[train_mask_t], weight=class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_t, edge_index_t)
            val_pred = logits[val_mask_t].argmax(dim=1).numpy()
            val_true = y_t[val_mask_t].numpy()
            val_f1 = f1_score(val_true, val_pred, zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | loss {loss.item():.4f} | val F1 {val_f1:.4f} | best {best_val_f1:.4f}")

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (no val F1 improvement for {patience} epochs)")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x_t, edge_index_t)
        proba = F.softmax(logits, dim=1)[:, 1].numpy()
        pred = logits.argmax(dim=1).numpy()

    metrics = print_report(
        "GraphSAGE (GNN)",
        y_t[test_mask_t].numpy(),
        pred[test_mask],
        proba[test_mask],
    )

    # --- persist everything needed for evaluate.py / explain.py / app.py ---
    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "models/fraud_gnn.pt")

    with open("models/gnn_graph.pkl", "wb") as f:
        pickle.dump({
            "graph": graph,
            "x_normalized": x,
            "feature_mean": mean,
            "feature_std": std,
            "train_mask": train_mask,
            "val_mask": val_mask,
            "test_mask": test_mask,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
        }, f)

    with open("models/gnn_results.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved model -> models/fraud_gnn.pt")
    print("Saved graph + splits -> models/gnn_graph.pkl")
    return model, graph, metrics


if __name__ == "__main__":
    train()
