#!/bin/bash
# Jeden run na klastrze: trening, a potem predykcje dla val i test.
# Nie wywołuj go bezpośrednio, tylko przez slurm/submit.sh. Ten ustawia zasoby oraz zmienne
# CLUSTER, MODEL, METHOD, SCENARIO, SEED i NUM_GPUS.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "slurm/clusters/$CLUSTER.sh"

PYTHON="$ISTS_WORK/env/bin/python"
export HF_HUB_OFFLINE=1  # modele są już pobrane (scripts/download_models.sh)
RUN="${MODEL}_${METHOD}_${SCENARIO}_s${SEED}"
TRAIN_ARGS=(--model "$MODEL" --method "$METHOD" --scenario "$SCENARIO" --seed "$SEED")

echo "Run $RUN | job $SLURM_JOB_ID | $(hostname) | GPU: $NUM_GPUS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$METHOD" = full ] && [ "$NUM_GPUS" -gt 1 ]; then
    # Pełny FT: jeden proces na kartę, FSDP dzieli model między karty.
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" \
        -m ists.train "${TRAIN_ARGS[@]}"
else
    # LoRA/QLoRA: jeden proces; przy kilku kartach model jest rozkładany warstwami.
    "$PYTHON" -m ists.train "${TRAIN_ARGS[@]}"
fi

"$PYTHON" -m ists.predict --run "$RUN"
