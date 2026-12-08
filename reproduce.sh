#!/usr/bin/env bash
# One command to reproduce every number and figure in the report.
set -euo pipefail
pip install -r requirements.txt
python scripts/download_data.py
DATA_DIR=$(dirname "$(find data -type d -name 01 | head -1)")
python run_all.py --data_dir "$DATA_DIR" --nn cnn --out results
