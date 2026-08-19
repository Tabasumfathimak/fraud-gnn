"""
Streamlit demo app for the GNN fraud detection system.

Run from the project root with:
    streamlit run app/app.py

Requires that you've already run, in order:
    python data/generate_data.py
    python src/train_baselines.py
    python src/train_gnn.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).parent.parent / "src"))
from graph_builder import GraphData  # noqa: F401  (needed for unpickling)
from explain import load_artifacts, explain_node

st.set_page_config(page_title="Fraud Detection AI", page_icon="🚨", layout="wide")


@st.cache_resource
def get_artifacts():
    model, graph, artifacts = load_artifacts(
        model_path=str(Path(__file__).parent.parent / "models" / "fraud_gnn.pt"),
        graph_path=str(Path(__file__).parent.parent / "models" / "gnn_graph.pkl"),
    )
    return model, graph, artifacts


def main():
    st.title("🚨 Fraud Detection AI — Graph Neural Network")
    st.caption("GraphSAGE model over a customer/merchant transaction graph, with per-prediction explanations.")

    models_dir = Path(__file__).parent.parent / "models"
    if not (models_dir / "fraud_gnn.pt").exists():
        st.error(
            "No trained model found. Run these first from the project root:\n\n"
            "```\npython data/generate_data.py\npython src/train_gnn.py\n```"
        )
        return

    model, graph, artifacts = get_artifacts()
    customer_ids = [nid for nid, t in zip(graph.node_ids, graph.node_types) if t == 0]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Check a customer")
        selected = st.selectbox("Customer ID", options=sorted(customer_ids))
        run_check = st.button("CHECK CUSTOMER", type="primary", use_container_width=True)

        if (models_dir / "baseline_results.json").exists():
            st.subheader("Model comparison")
            import json
            with open(models_dir / "gnn_results.json") as f:
                gnn_metrics = json.load(f)
            with open(models_dir / "baseline_results.json") as f:
                baseline_metrics = json.load(f)

            rows = []
            for name, m in baseline_metrics.items():
                rows.append({"Model": name, **{k: round(v, 3) for k, v in m.items()}})
            rows.append({"Model": "GraphSAGE (GNN)", **{k: round(v, 3) for k, v in gnn_metrics.items()}})
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
            st.caption(
                "Note: baselines are trained/evaluated on individual transactions; "
                "the GNN is evaluated per customer (entity-level). Not a perfectly "
                "apples-to-apples comparison — see README for details."
            )

    with col2:
        if run_check:
            result = explain_node(selected)

            proba = result["fraud_probability"]
            label = result["predicted_label"]

            if label == "FRAUD":
                st.error(f"### 🚨 HIGH RISK — {selected}")
            else:
                st.success(f"### ✅ Looks legitimate — {selected}")

            st.metric("Fraud probability", f"{proba:.1%}")
            st.progress(min(proba, 1.0))

            st.subheader("Why?")
            fc1, fc2 = st.columns(2)

            with fc1:
                st.markdown("**Top contributing features**")
                for f in result["top_contributing_features"]:
                    arrow = "🔺" if f["contribution"] > 0 else "🔻"
                    st.write(f"{arrow} `{f['feature']}` ({f['contribution']:+.3f})")

            with fc2:
                st.markdown("**Top contributing connections**")
                any_shown = False
                for n in result["top_contributing_neighbors"]:
                    if n["probability_drop_if_removed"] > 0.001:
                        st.write(f"🔗 `{n['neighbor_id']}` — removing this link drops "
                                 f"fraud score by {n['probability_drop_if_removed']:.1%}")
                        any_shown = True
                if not any_shown:
                    st.caption("No single connection dominates this prediction — "
                               "the score comes mainly from this account's own features.")
        else:
            st.info("Select a customer on the left and click **CHECK CUSTOMER** to see a prediction and explanation.")


if __name__ == "__main__":
    main()
