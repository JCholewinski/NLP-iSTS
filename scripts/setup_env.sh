#!/bin/bash
# Jednorazowa instalacja środowiska Pythona na klastrze (na węźle logowania, potrzebny internet).
# Użycie: bash scripts/setup_env.sh athena
set -euo pipefail
cd "$(dirname "$0")/.."
source "slurm/clusters/$1.sh"

type module >/dev/null 2>&1 || source /etc/profile  # polecenie module w skrypcie nieinteraktywnym
module load "$CONDA_MODULE"

# Kanał conda-forge zamiast domyślnych kanałów Anacondy, które wymagają akceptacji ich regulaminu.
conda create --yes --prefix "$ISTS_WORK/env" --override-channels --channel conda-forge python=3.12
"$ISTS_WORK/env/bin/pip" install -r requirements.txt
"$ISTS_WORK/env/bin/python" -c \
    "import torch, transformers, trl, peft; print('OK:', torch.__version__, transformers.__version__, trl.__version__, peft.__version__)"
