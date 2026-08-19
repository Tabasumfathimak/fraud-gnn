"""
Runs the full pipeline end to end: generate data -> preprocess ->
train baselines -> build graph & train GNN.

Usage:
    python run_pipeline.py                       # default-sized dataset
    python run_pipeline.py --n_transactions 50000 # larger dataset

After this finishes, launch the demo app with:
    streamlit run app/app.py
"""

import argparse
import subprocess
import sys


def run(cmd: list):
    print(f"\n{'='*70}\n$ {' '.join(cmd)}\n{'='*70}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Command failed: {' '.join(cmd)}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_customers", type=int, default=2000)
    parser.add_argument("--n_merchants", type=int, default=300)
    parser.add_argument("--n_transactions", type=int, default=50000)
    args = parser.parse_args()

    python = sys.executable

    run([python, "data/generate_data.py",
         "--n_customers", str(args.n_customers),
         "--n_merchants", str(args.n_merchants),
         "--n_transactions", str(args.n_transactions)])

    run([python, "src/preprocessing.py"])
    run([python, "src/train_baselines.py"])
    run([python, "src/train_gnn.py"])

    print("\nPipeline complete. Launch the demo with:\n    streamlit run app/app.py")


if __name__ == "__main__":
    main()
