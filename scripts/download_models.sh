#!/bin/bash
# Pobiera wagi modeli do $HF_HOME. Uruchom na węźle logowania: joby działają bez internetu
# (HF_HUB_OFFLINE=1). Modele Llama wymagają wcześniej: $ISTS_WORK/env/bin/hf auth login
# Użycie: bash scripts/download_models.sh athena qwen3-8b qwen3-32b
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER=$1
shift
source "slurm/clusters/$CLUSTER.sh"

for MODEL in "$@"; do
    REPO_ID=$("$ISTS_WORK/env/bin/python" -c "from ists.config import MODELS; print(MODELS['$MODEL'])")
    "$ISTS_WORK/env/bin/hf" download "$REPO_ID"
done
