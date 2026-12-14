# LEM (WCSS, PLGrid): węzeł = 4× H100 94 GB, 64 rdzenie, ~1 TB RAM; limit zadania 3 dni.
# Nazwę partycji i konta sprawdź po zalogowaniu:
#   sinfo -s
#   sacctmgr show assoc user=$USER format=account,partition

ACCOUNT=""  # TODO: konto grantu na LEM (z sacctmgr)
PARTITION=plgrid-lem-gpu  # TODO: potwierdź w sinfo
CPUS_PER_GPU=16
MEM_PER_GPU_GB=200
CONDA_MODULE=Miniforge3/24.11

# Środowisko, wagi modeli i checkpointy (dziesiątki GB): katalog z dużą ilością miejsca, nie $HOME.
export ISTS_WORK="${ISTS_WORK:?Ustaw ISTS_WORK na katalog z dużą ilością miejsca}"
export HF_HOME="$ISTS_WORK/hf"

# Wypisuje "<liczba GPU> <limit czasu>" dla pary (model, metoda).
resources() {
    case "$1:$2" in
        *:full)      echo "4 12:00:00" ;;  # FSDP na 4 kartach: 1 przykład na kartę = efektywny batch 4
        qwen3-32b:*) echo "1 24:00:00" ;;  # 32B w bf16 mieści się na jednej H100 94 GB
        *)           echo "1 08:00:00" ;;
    esac
}
