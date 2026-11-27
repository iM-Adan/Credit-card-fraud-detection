#!/usr/bin/env bash
# Download the Sparkov credit card fraud dataset from Kaggle into data/raw/.
# Requires a Kaggle API token: https://www.kaggle.com/docs/api  (~/.kaggle/kaggle.json)
# Manual alternative: download from https://www.kaggle.com/datasets/kartik2112/fraud-detection
# and place fraudTest.csv (and optionally fraudTrain.csv) in data/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
pip install -q kaggle
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
ls -lh data/raw
