#!/bin/bash
# Zgłasza runy do SLURM-a: osobny job dla każdego seeda (domyślnie 1–5).
#
# Użycie:  slurm/submit.sh <klaster> <model> <metoda> <scenariusz> [seedy...]
#   slurm/submit.sh athena qwen3-8b lora gold
#   slurm/submit.sh athena qwen3-8b full system_b 1 2
#   DRY_RUN=1 slurm/submit.sh athena qwen3-8b qlora gold   # tylko wypisuje komendy sbatch

set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 4 ]; then
    sed -n '2,8p' "$0"
    exit 1
fi
CLUSTER=$1 MODEL=$2 METHOD=$3 SCENARIO=$4
shift 4
[ $# -gt 0 ] || set -- 1 2 3 4 5

source "slurm/clusters/$CLUSTER.sh"
if [ -z "$ACCOUNT" ]; then
    echo "Uzupełnij konto grantu w slurm/clusters/$CLUSTER.sh" >&2
    exit 1
fi
RESOURCES=$(resources "$MODEL" "$METHOD")
read -r GPUS TIME <<< "$RESOURCES"
mkdir -p logs

for SEED in "$@"; do
    ${DRY_RUN:+echo} sbatch \
        --job-name "${MODEL}_${METHOD}_${SCENARIO}_s${SEED}" \
        --partition "$PARTITION" \
        --account "$ACCOUNT" \
        --gres "gpu:$GPUS" \
        --cpus-per-task "$((GPUS * CPUS_PER_GPU))" \
        --mem "$((GPUS * MEM_PER_GPU_GB))G" \
        --time "$TIME" \
        --export "ALL,CLUSTER=$CLUSTER,MODEL=$MODEL,METHOD=$METHOD,SCENARIO=$SCENARIO,SEED=$SEED,NUM_GPUS=$GPUS" \
        slurm/job.sbatch
done
