#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/search_mineshop_screen_words_gpu.py --benchmark-seconds "${1:-30}"
