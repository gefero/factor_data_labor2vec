#!/usr/bin/env bash
# Fase 4b (plans/PLAN_v1_1_fase4b.md): ajusta en T1, T3, T4 y T2c los pre-entrenados de v0 con semillas 1 y 2
# (pre_150ep_s1, pre_150ep_s2), con las semillas de ajuste 0, 1 y 2: 24 jobs. Se corre en Mendieta, desde ~/labor2vec/v0:
#
#   CORREO=usuario@dominio bash scripts/cluster/fase4b_encolar.sh
#   bash scripts/cluster/fase4b_encolar.sh --listar        # sólo muestra los comandos
#
# Resultados en runs/pre_s1/<corrida> y runs/pre_s2/<corrida>, con los nombres de corrida de v0
# (t1_l2v_lr0001{,_s1,_s2}, t3_l2v_s*, t4_l2v_s*, t2c_l2v_s*). Saltea las que ya tienen predicciones.
set -euo pipefail
LISTAR=${1:-}
cd "$HOME/labor2vec/v0"
[[ -n "$LISTAR" ]] || : "${CORREO:?falta CORREO (aviso por mail de cada job)}"
mkdir -p logs

n=0
for p in 1 2; do
    PRE="$HOME/labor2vec/v0/runs/pre_150ep_s$p/modelo_final.pt"
    test -f "$PRE"
    for t in t1 t3 t4 t2c; do
        for s in 0 1 2; do
            if [[ $t == t1 ]]; then
                nombre=$([[ $s == 0 ]] && echo t1_l2v_lr0001 || echo "t1_l2v_lr0001_s$s")
                extra=(--set ajuste.lr=0.001)   # el yaml de T1 trae 0,01; la corrida elegida por validación usó 0,001
            else
                nombre="${t}_l2v_s$s"
                extra=()
            fi
            carpeta="pre_s$p/$nombre"
            if [[ -e "runs/$carpeta/predicciones_test.parquet" ]]; then
                echo "ya hecha: $carpeta"; continue
            fi
            job="p${p}_${t}_s$s"
            cmd=(scripts/cluster/ajustar.sbatch "$carpeta" "configs/ajuste_$t.yaml" --set "semilla=$s"
                 --set "preentrenado=$PRE" "${extra[@]}")
            if [[ -n "$LISTAR" ]]; then
                echo "sbatch -J $job ${cmd[*]}"
            else
                echo -n "$job ($carpeta): "
                sbatch --mail-type=BEGIN,END,FAIL --mail-user="$CORREO" -J "$job" "${cmd[@]}"
            fi
            n=$((n + 1))
        done
    done
done
echo "$n jobs ${LISTAR:+(sin encolar)}"
