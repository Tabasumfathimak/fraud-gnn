# Fraud Detection in Financial Transactions Using Graph Neural Networks and Explainable AI

A fraud detection system that represents customers and merchants as a
graph (not independent tabular rows), trains a GraphSAGE GNN over that
graph, compares it against traditional ML baselines, and explains each
prediction at both the feature level and the connection level.

```
Customer A ──$500──> Merchant M1 <──$500── Customer B (flagged)
     │
   Device shared with Customer B
```

Instead of scoring each transaction in isolation, the GNN learns from
**who an account is connected to** — shared merchants, transfer
partners, shared devices — which is exactly the signal traditional
row-by-row models can't see.

## Status

This ships with a **synthetic dataset generator** (`data/generate_data.py`)
that embeds realistic fraud-ring structure (clusters of accounts/merchants
transacting heavily with each other, shared devices, odd-hour and
just-under-threshold amounts). Everything — preprocessing, graph
construction, baselines, GNN training, explainability, and the Streamlit
app — is fully implemented and has been run end-to-end.

**To use real data**, drop a CSV with the schema below into
`data/raw/transactions.csv` and skip `generate_data.py`. Nothing else
in the pipeline needs to change.

```
transaction_id, customer_id, counterpart_customer_id, merchant_id,
amount, transaction_time, transaction_type, location, device_id,
payment_method, is_fraud
```
(`counterpart_customer_id` is only used for customer-to-customer transfers; leave blank for purchases.)

## Results (synthetic dataset: 1,500 customers, 200 merchants, 30,000 transactions, 3.17% fraud rate)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.539 | 0.880 | 0.668 | 0.934 | 0.524 |
| Random Forest | 0.561 | 0.845 | 0.674 | 0.927 | 0.580 |
| XGBoost | 0.565 | 0.824 | 0.671 | 0.929 | 0.548 |
| **GraphSAGE (GNN)** | **1.000** | 0.659 | **0.795** | 0.797 | 0.759 |

**Important caveat, stated plainly so you can speak to it in an interview:**
the baselines are evaluated **per transaction**; the GNN is evaluated
**per customer** (entity-level — see "Why entity-level graphs" below).
These are related but not identical prediction tasks, so this table is
directionally informative, not a strictly apples-to-apples benchmark.
If you want a rigorous comparison, aggregate the baseline's
transaction-level predictions up to the customer level (e.g. "flag if
any transaction is flagged") before comparing F1 scores — that's a
good next step and a good thing to mention if asked.

Regenerate this table any time with `python run_pipeline.py` — numbers
depend on the random seed and dataset size, so don't be surprised if
they shift slightly.

## Why entity-level graphs, not transaction-level

Nodes = customers and merchants. Edges = "a transaction occurred
between these two entities." A customer node is labeled fraud if any
of their transactions is fraudulent. Merchant nodes participate in
message-passing (so the model can learn "this merchant is a fraud
hub") but aren't classified themselves. This is the standard
formulation for GNN fraud detection — it's what lets the model answer
"is this account suspicious given who it's connected to," which is the
whole point of using a graph.

## Why GraphSAGE implemented in plain PyTorch, not `torch_geometric`

`torch_geometric` + `torch-scatter`/`torch-sparse` wheels are tightly
version-locked to a specific PyTorch build and are a common source of
Windows install failures — the same category of problem as the
`faiss-cpu`/OpenMP conflicts you've hit on other projects. `src/model.py`
implements the SAGEConv mean-aggregator directly with `index_add_`
(no extra dependencies beyond `torch` itself). If you outgrow this
later, the architecture maps directly onto `torch_geometric.nn.SAGEConv`,
so swapping it in is a small, contained change.

## Explainability

`src/explain.py` gives two things per prediction, no SHAP/GNNExplainer
dependency required:

1. **Feature saliency** (gradient × input) — which of the account's own
   features pushed the score toward fraud.
2. **Neighbor ablation** — for each connected merchant/account, remove
   that edge and re-run the forward pass. The drop in fraud probability
   tells you which specific connection is driving the flag.

```python
from src.explain import explain_node
explain_node("CUST_000042")
# -> {"fraud_probability": 0.94, "predicted_label": "FRAUD",
#     "top_contributing_features": [...],
#     "top_contributing_neighbors": [...]}
```

## Project structure

```
fraud-gnn/
├── data/
│   ├── generate_data.py       # synthetic dataset with embedded fraud rings
│   ├── raw/                   # transactions.csv lands here
│   └── processed/             # feature-engineered version
├── src/
│   ├── preprocessing.py       # cleaning + feature engineering (transaction-level)
│   ├── graph_builder.py       # builds the customer/merchant entity graph
│   ├── model.py                # GraphSAGE in plain PyTorch
│   ├── train_baselines.py     # Logistic Regression, Random Forest, XGBoost
│   ├── train_gnn.py           # trains + saves the GNN
│   ├── evaluate.py            # shared metrics (precision/recall/F1/ROC-AUC/PR-AUC)
│   └── explain.py             # feature saliency + neighbor ablation
├── app/
│   └── app.py                  # Streamlit demo
├── models/                     # trained models land here (gitignored)
├── run_pipeline.py             # runs the whole thing end to end
├── requirements.txt
└── README.md
```

## Setup (Windows / VS Code, conda)

```
conda create -n fraud-gnn python=3.11 -y
conda activate fraud-gnn
pip install -r requirements.txt
```

`torch` will install its CPU build by default via plain `pip install torch`
on most setups. If you have an NVIDIA GPU and want CUDA acceleration,
check the correct index URL for your CUDA version at
https://pytorch.org/get-started/locally/ and install torch from there
*before* running `pip install -r requirements.txt` (pip will then see
it's already satisfied and skip it).

## Run it

```
python run_pipeline.py                        # generate data, train everything
streamlit run app/app.py                       # launch the demo UI
```

Or step by step:

```
python data/generate_data.py --n_customers 2000 --n_merchants 300 --n_transactions 50000
python src/preprocessing.py
python src/train_baselines.py
python src/train_gnn.py
python src/explain.py                           # prints an example explanation
```

## Fraud datasets are imbalanced — why accuracy is the wrong headline metric

With ~3% fraud, a model that predicts "everything is legitimate" scores
97% accuracy while catching zero fraud. That's why every script here
reports **precision, recall, F1, ROC-AUC, and PR-AUC** instead, with
**recall** weighted heavily in the discussion — missing real fraud is
usually more costly than a false alarm. Class imbalance is handled via
`class_weight="balanced"` (baselines) and inverse-frequency class
weighting in the cross-entropy loss (GNN).

## What to say in an interview

> "Traditional fraud models treat each transaction as an independent
> row. I represented customers and merchants as a graph and used
> GraphSAGE, which aggregates each node's own features together with
> its neighbors' features — so the model can pick up on patterns like
> 'this account transacts with several other suspicious accounts and
> shares a device with one of them,' which row-level models can't see
> at all. I benchmarked it against Logistic Regression, Random Forest
> and XGBoost on precision/recall/F1/ROC-AUC/PR-AUC rather than
> accuracy, since the dataset is ~97% legitimate transactions. I also
> built a lightweight explainability layer — feature saliency plus
> neighbor-ablation — so every flagged account comes with a reason,
> not just a score."

## Honest limitations (know these before an interviewer asks)

- **Synthetic data**: the fraud rings are procedurally generated, so
  the GNN's advantage is somewhat "designed in" — real transaction
  graphs are messier. Swap in a real dataset (e.g. IEEE-CIS, PaySim,
  or your own export matching the schema above) to get a result you
  can defend as genuinely learned rather than partly synthetic-by-construction.
- **Entity-level vs transaction-level evaluation** isn't strictly
  comparable, as noted above.
- **No temporal graph snapshots**: the graph is static (built from all
  transactions at once). A more advanced version would build rolling
  graph snapshots so the model can't "see the future" relative to any
  given prediction — a natural Phase 10 if you want to extend this
  further.
- **Single train/test split**, not cross-validated — fine for a
  portfolio project, worth mentioning as a known simplification.
