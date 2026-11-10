#!/usr/bin/env bash
# Encola la fase 4 de v1.1 (plans/PLAN_v1_1_fase4.md) en Mendieta. Se corre en el cluster, desde ~/labor2vec/v1_1:
#
#   CORREO=usuario@dominio bash scripts/cluster/fase4_encolar.sh 1     # tanda 1 = bloque A (34 jobs)
#   CORREO=usuario@dominio bash scripts/cluster/fase4_encolar.sh 2     # tanda 2 = bloques B y C (27 jobs)
#   ... fase4_encolar.sh 1 --listar                                    # sólo muestra los comandos
#
# Las tres corridas de prueba (t1_l2v_lr0001, t1_gru_s0, t1_scratch_s0) ya están hechas y no se repiten.
# Carpetas: runs/<corrida> (v1.1, GRU y sin pre-entrenar) y runs/v1pre/<corrida> (transformer desde el pre-entrenado de v1).
# Nombres de corrida iguales a los de v0; el transformer de T1 se llama t1_l2v_lr0001{,_s1,_s2}.
set -euo pipefail
TANDA=${1:?tanda 1 o 2}
LISTAR=${2:-}
cd "$HOME/labor2vec/v1_1"
[[ -n "$LISTAR" ]] || : "${CORREO:?falta CORREO (aviso por mail de cada job)}"
PRE_V1="$HOME/labor2vec/v1/runs/pre_150ep/modelo_final.pt"
test -f "$PRE_V1" && test -f runs/pre_150ep/modelo_final.pt
mkdir -p logs runs/v1pre

n=0
encolar() {  # encolar JOB NOMBRE CONFIG [--set ...]
    local job=$1 nombre=$2 config=$3
    shift 3
    if [[ -e "runs/$nombre/predicciones_test.parquet" ]]; then
        echo "ya hecha: $nombre"; return
    fi
    local cmd=(sbatch -J "$job" scripts/cluster/ajustar.sbatch "$nombre" "$config" "$@")
    if [[ -n "$LISTAR" ]]; then
        echo "${cmd[*]}"
    else
        echo -n "$job ($nombre): "
        sbatch --mail-type=BEGIN,END,FAIL --mail-user="$CORREO" -J "$job" scripts/cluster/ajustar.sbatch "$nombre" "$config" "$@"
    fi
    n=$((n + 1))
}

l2v() {  # nombre de la corrida del transformer
    local t=$1 s=$2
    if [[ $t == t1 ]]; then
        [[ $s == 0 ]] && echo t1_l2v_lr0001 || echo "t1_l2v_lr0001_s$s"
    else
        echo "${t}_l2v_s$s"
    fi
}

transformers() {  # transformers TAREAS...: v1.1 y v1, semillas 0-2
    for t in "$@"; do
        for s in 0 1 2; do
            encolar "v11_${t}_l2v_s$s" "$(l2v "$t" "$s")" "configs/ajuste_$t.yaml" --set "semilla=$s"
        done
    done
    for t in "$@"; do
        for s in 0 1 2; do
            encolar "v1_${t}_l2v_s$s" "v1pre/$(l2v "$t" "$s")" "configs/ajuste_$t.yaml" --set "semilla=$s" --set "preentrenado=$PRE_V1"
        done
    done
}

case "$TANDA" in
1)
    transformers t1 t2 t3 t4
    for t in t1 t2 t3 t4; do
        for s in 0 1 2; do
            encolar "v11_${t}_gru_s$s" "${t}_gru_s$s" "configs/gru_$t.yaml" --set "semilla=$s"
        done
    done
    ;;
2)
    transformers t2c t3d t4c
    for t in t2c t3d t4c; do
        encolar "v11_${t}_gru_s0" "${t}_gru_s0" "configs/gru_$t.yaml" --set semilla=0
    done
    for t in t1 t2 t3 t4 t2c t3d t4c; do
        encolar "v11_${t}_scratch_s0" "${t}_scratch_s0" "configs/ajuste_$t.yaml" --set semilla=0 --set ajuste.desde_cero=true
    done
    ;;
*)
    echo "tanda desconocida: $TANDA (1 o 2)" >&2; exit 1 ;;
esac
echo "$n jobs ${LISTAR:+(sin encolar)}"
