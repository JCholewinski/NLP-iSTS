# Athena (Cyfronet, PLGrid) – domyślny klaster projektu.
# Węzeł: 8× A100 40 GB (najmocniejsze karty na Athenie), 128 rdzeni, 1 TB RAM; limit zadania 48 h.
# Logowanie: ssh <login>@athena.cyfronet.pl

GRANT=""  # TODO: nazwa grantu z portalu PLGrid
ACCOUNT="${GRANT:+$GRANT-gpu-a100}"  # konta GPU na Athenie mają przyrostek -gpu-a100
PARTITION=plgrid-gpu-a100
CPUS_PER_GPU=16
MEM_PER_GPU_GB=120
CONDA_MODULE=Miniconda3/25.7.0-2

# Pełny FT 8B na 4× A100 40 GB: stan treningu (~128 GB) trzymamy w RAM-ie węzła, nie na kartach.
FULL_FT_ARGS=(--fsdp-cpu-offload)

# Środowisko, wagi modeli i checkpointy (dziesiątki GB) trzymamy na scratchu, nie w $HOME.
export ISTS_WORK="${ISTS_WORK:-${SCRATCH:?Brak zmiennej SCRATCH, ustaw ręcznie ISTS_WORK}/ists}"
export HF_HOME="$ISTS_WORK/hf"

# Wypisuje "<liczba kart> <limit czasu>" dla pary (model, metoda).
resources() {
    case "$1:$2" in
        # Test infrastruktury: krótki limit czasu pozwala wejść w luki w kolejce (backfill).
        qwen3-0.6b:full) echo "4 02:00:00" ;;
        qwen3-0.6b:*)    echo "1 02:00:00" ;;
        *:full)          echo "4 24:00:00" ;;  # FSDP, 1 przykład na kartę = efektywny batch 4
        qwen3-32b:lora)  echo "4 24:00:00" ;;  # 64 GB wag w bf16 nie mieści się na jednej karcie
        qwen3-32b:qlora) echo "1 24:00:00" ;;
        *)               echo "1 04:00:00" ;;  # modele ~8B z LoRA/QLoRA (8B LoRA: zmierzone ok. 1 h)
    esac
}
