#!/bin/bash
# Jeden run na klastrze: trening → predykcje (val, test) → ewaluacja oficjalnymi skryptami.
# Nie wywołuj go bezpośrednio, tylko przez slurm/submit.sh. Ten ustawia zasoby oraz zmienne
# CLUSTER, MODEL, METHOD, SCENARIO, SEED i NUM_GPUS.
# Ponowne zgłoszenie tego samego runu pomija skończone etapy (np. gdy predykcjom zabrakło pamięci).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "slurm/clusters/$CLUSTER.sh"

PYTHON="$ISTS_WORK/env/bin/python"
export HF_HUB_OFFLINE=1  # modele są już pobrane (scripts/download_models.sh)
RUN="${MODEL}_${METHOD}_${SCENARIO}_s${SEED}"
RUN_DIR="runs/$RUN"
TRAIN_ARGS=(--model "$MODEL" --method "$METHOD" --scenario "$SCENARIO" --seed "$SEED")

echo "Run $RUN | job $SLURM_JOB_ID | $(hostname) | karty: $NUM_GPUS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

train() {
    if [ "$METHOD" = full ] && [ "$NUM_GPUS" -gt 1 ]; then
        # Pełny FT: jeden proces na kartę, FSDP dzieli model między karty.
        "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" \
            -m ists.train "${TRAIN_ARGS[@]}" "${FULL_FT_ARGS[@]}"
    else
        # LoRA/QLoRA: jeden proces; przy kilku kartach model jest rozkładany warstwami.
        "$PYTHON" -m ists.train "${TRAIN_ARGS[@]}"
    fi
}

# 1. Trening
if [ -f "$RUN_DIR/config.json" ] && [ -d "$ISTS_WORK/models/$RUN" ]; then
    echo "Trening już zrobiony, pomijam."
else
    train
fi

# 2. Predykcje
if [ -f "$RUN_DIR/pred_val.jsonl" ] && [ -f "$RUN_DIR/pred_test.jsonl" ]; then
    echo "Predykcje już są, pomijam."
else
    "$PYTHON" -m ists.predict --run "$RUN"
fi

# 3. Ewaluacja (kilka sekund, zawsze od nowa): runs/<run>/metrics_val.json i metrics.json
for SPLIT in val test; do
    "$PYTHON" scripts/evaluate.py --config configs/eval.json \
        --run-dir "$RUN_DIR" --split "$SPLIT" --scenario "$SCENARIO"
done
