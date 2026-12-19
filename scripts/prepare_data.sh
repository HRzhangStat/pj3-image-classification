#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 src/data_prep.py --output data/manifest.json --stats-dir outputs/data "$@"
