"""
Builds an entity-relationship graph from the transaction table.

Design decision: nodes are ENTITIES (customers and merchants), not
transactions. Edges represent "at least one transaction occurred between
these two entities". This is the standard formulation for GNN-based
fraud detection (it lets the model learn "who is connected to whom",
which is the whole point of using a graph instead of tabular ML).

Only customer nodes carry a fraud label and are included in the
train/val/test masks -- merchant nodes participate in message passing
(so the model can learn "this merchant is a fraud hub") but are not
classified themselves.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class GraphData:
    node_ids: list            # entity id per node index
    node_types: np.ndarray    # 0 = customer, 1 = merchant
    x: np.ndarray             # [num_nodes, num_features]
    edge_index: np.ndarray    # [2, num_edges], bidirectional
    y: np.ndarray             # [num_nodes], -1 for unlabeled (merchant) nodes
    feature_names: list


def _entity_features(df: pd.DataFrame, entity_col: str, prefix: str) -> pd.DataFrame:
    """Aggregate transaction-level stats into per-entity node features."""
    g = df.groupby(entity_col)
    feats = pd.DataFrame({
        f"{prefix}_txn_count": g.size(),
        f"{prefix}_avg_amount": g["amount"].mean(),
        f"{prefix}_std_amount": g["amount"].std().fillna(0),
        f"{prefix}_max_amount": g["amount"].max(),
        f"{prefix}_night_ratio": g["is_night"].mean() if "is_night" in df.columns else 0.0,
        f"{prefix}_unique_locations": g["location"].nunique() if "location" in df.columns else 0,
        f"{prefix}_near_threshold_ratio": g["is_near_threshold"].mean() if "is_near_threshold" in df.columns else 0.0,
    })
    return feats


def build_graph(df: pd.DataFrame, fraud_label_threshold: float = 0.0) -> GraphData:
    """
    df: raw (not one-hot encoded) transaction dataframe with columns
        customer_id, counterpart_customer_id, merchant_id, amount,
        is_night, location, is_near_threshold, is_fraud
    fraud_label_threshold: a customer is labeled fraud (1) if the
        fraction of their transactions flagged fraud exceeds this value.
        0.0 means "at least one fraudulent transaction".
    """
    df = df.copy()

    customer_feats = _entity_features(df, "customer_id", "cust")
    merchant_df = df[df["merchant_id"] != ""]
    merchant_feats = _entity_features(merchant_df, "merchant_id", "merch") if len(merchant_df) else pd.DataFrame()

    # customer fraud label: fraction of their transactions marked fraud
    cust_fraud_rate = df.groupby("customer_id")["is_fraud"].mean()
    cust_label = (cust_fraud_rate > fraud_label_threshold).astype(int)

    customer_ids = customer_feats.index.tolist()
    merchant_ids = merchant_feats.index.tolist() if len(merchant_feats) else []

    all_ids = customer_ids + merchant_ids
    id_to_idx = {eid: i for i, eid in enumerate(all_ids)}
    node_types = np.array([0] * len(customer_ids) + [1] * len(merchant_ids))

    # align feature columns: customers and merchants have different raw
    # stat columns (cust_* vs merch_*) so we union them and fill 0 for
    # the entity type where a given stat doesn't apply
    feature_names = sorted(set(customer_feats.columns) | set(merchant_feats.columns))

    cust_block = customer_feats.reindex(columns=feature_names, fill_value=0.0)
    if len(merchant_feats):
        merch_block = merchant_feats.reindex(columns=feature_names, fill_value=0.0)
        x = pd.concat([cust_block, merch_block], axis=0).values.astype(np.float32)
    else:
        x = cust_block.values.astype(np.float32)

    # add a one-hot "is_merchant" indicator feature so the model can
    # distinguish entity type directly
    is_merchant_col = node_types.reshape(-1, 1).astype(np.float32)
    x = np.concatenate([x, is_merchant_col], axis=1)
    feature_names = feature_names + ["is_merchant"]

    y = np.full(len(all_ids), -1, dtype=np.int64)
    for cid in customer_ids:
        y[id_to_idx[cid]] = int(cust_label.get(cid, 0))

    # --- edges ---
    edges = set()

    # customer -> merchant edges
    cm = df[df["merchant_id"] != ""][["customer_id", "merchant_id"]].drop_duplicates()
    for cust, merch in cm.itertuples(index=False):
        if cust in id_to_idx and merch in id_to_idx:
            a, b = id_to_idx[cust], id_to_idx[merch]
            edges.add((a, b))
            edges.add((b, a))

    # customer -> customer edges (transfers)
    cc = df[df["counterpart_customer_id"] != ""][["customer_id", "counterpart_customer_id"]].drop_duplicates()
    for cust, counterpart in cc.itertuples(index=False):
        if cust in id_to_idx and counterpart in id_to_idx:
            a, b = id_to_idx[cust], id_to_idx[counterpart]
            edges.add((a, b))
            edges.add((b, a))

    if not edges:
        # avoid an empty edge_index crashing downstream code
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = np.array(sorted(edges), dtype=np.int64).T

    return GraphData(
        node_ids=all_ids,
        node_types=node_types,
        x=x,
        edge_index=edge_index,
        y=y,
        feature_names=feature_names,
    )


def make_masks(graph: GraphData, train_frac=0.7, val_frac=0.15, seed=42):
    """Split labeled (customer) nodes into train/val/test. Merchant nodes
    are never included in any mask since they have no ground-truth label."""
    rng = np.random.default_rng(seed)
    labeled_idx = np.where(graph.y >= 0)[0]
    rng.shuffle(labeled_idx)

    n = len(labeled_idx)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_idx = labeled_idx[:n_train]
    val_idx = labeled_idx[n_train:n_train + n_val]
    test_idx = labeled_idx[n_train + n_val:]

    num_nodes = len(graph.y)
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return train_mask, val_mask, test_mask


if __name__ == "__main__":
    from preprocessing import load_raw, clean

    df = clean(load_raw())
    # need is_night / is_near_threshold which are added in engineer_features;
    # recompute the minimal ones needed here directly for standalone testing
    df["hour"] = df["transaction_time"].dt.hour
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)
    df["is_near_threshold"] = df["amount"].apply(lambda a: 1 if 9000 <= a < 10000 else 0)

    graph = build_graph(df)
    print(f"Nodes: {len(graph.node_ids):,} (customers: {(graph.node_types==0).sum():,}, "
          f"merchants: {(graph.node_types==1).sum():,})")
    print(f"Edges (directed, both directions counted): {graph.edge_index.shape[1]:,}")
    print(f"Feature dim: {graph.x.shape[1]}")
    print(f"Labeled fraud customers: {(graph.y==1).sum():,} / {(graph.y>=0).sum():,}")
