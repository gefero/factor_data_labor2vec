"""Fase 4b de v1.1: ¿la diferencia entre versiones supera el azar del pre-entrenamiento?

    PYTHONPATH=src ../v0/.venv/bin/python scripts/fase4b_comparar.py [--tareas t1 t3 t4 t2c] [--bootstrap 1000]

Plan: `plans/PLAN_v1_1_fase4b.md`. Para cada tarea hay tres pre-entrenamientos de v0 (semillas 0, 1 y 2; cada uno ajustado con
3 semillas de ajuste fino) y uno de v1 y uno de v1.1. Se lee:
- v0 s0: `../v0/runs/<corrida>`; v0 s1 y s2: `../v0/runs/pre_s{1,2}/<corrida>`;
- v1: `runs/v1pre/<corrida>`; v1.1: `runs/<corrida>`.
Por tarea, en test y en validación: media de las 3 semillas de ajuste de cada pre-entrenamiento, diferencias pareadas con IC
(v1 y v1.1 contra cada v0; y entre los tres v0), y el criterio del plan: la versión con huecos supera el azar si queda por
encima de los TRES valores de v0 en test y en validación. Escribe `informes/fase4/fase4b.json` y `fase4b.md`.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import comparar_versiones as cv
from labor2vec.tareas import metricas
from labor2vec.tareas.evaluar import leer
from labor2vec.utiles.rutas import INFORMES, RAIZ

V0 = cv.V0_RUNS
MODELOS = {"v0 s0": V0, "v0 s1": V0 / "pre_s1", "v0 s2": V0 / "pre_s2", "v1": RAIZ / "runs" / "v1pre", "v1.1": RAIZ / "runs"}
V0S = ["v0 s0", "v0 s1", "v0 s2"]
HUECOS = ["v1", "v1.1"]


def corridas(t: str) -> dict:
    patron = "t1_l2v_lr0001*" if t == "t1" else f"{t}_l2v_s*"
    out = {}
    for nombre, base in MODELOS.items():
        cs = sorted(p for p in base.glob(patron) if (p / "predicciones_test.parquet").exists())
        assert len(cs) == 3, f"{t} {nombre}: {len(cs)} corridas con predicciones (se esperaban 3)"
        out[nombre] = cs
    return out


def tarea(args) -> tuple[str, dict]:
    t, n_boot = args
    _, etiqueta, K, principal = cv.TAREA[t]
    f = cv.funcion(principal, K)
    cs = corridas(t)
    res = {"metrica": principal, "corridas": {n: [c.name for c in v] for n, v in cs.items()}}
    for split in ("test", "val"):
        preds = {n: [leer(c, split) for c in v] for n, v in cs.items()}
        ids = {tuple(x["id_trabajador"]) for v in preds.values() for x in v}
        assert len(ids) == 1, f"{t} {split}: no son las mismas personas"
        y = preds["v1"][0][etiqueta].astype(int)
        P = {n: [cv._p(x, K) for x in v] for n, v in preds.items()}
        por_semilla = {n: [float(f(y, p)) for p in ps] for n, ps in P.items()}
        r = {"por_semilla": por_semilla, "media": {n: float(np.mean(v)) for n, v in por_semilla.items()}, "dif": {}}
        pares = [(a, b) for b in HUECOS for a in V0S] + [("v0 s0", "v0 s1"), ("v0 s0", "v0 s2"), ("v0 s1", "v0 s2")]
        for a, b in pares:
            d, lo, hi = metricas.bootstrap_diferencia(y, P[b], P[a], f, n_boot, semilla=5)
            r["dif"][f"{b} − {a}"] = [d, lo, hi]
        res[split] = r
    # criterio del plan
    c = {}
    for v in HUECOS:
        c[v] = {s: all(res[s]["media"][v] > res[s]["media"][a] for a in V0S) for s in ("test", "val")}
        c[v]["supera"] = c[v]["test"] and c[v]["val"]
        c[v]["menor_margen"] = {s: float(min(res[s]["media"][v] - res[s]["media"][a] for a in V0S)) for s in ("test", "val")}
    res["criterio"] = c
    res["rango_v0"] = {s: [min(res[s]["media"][a] for a in V0S), max(res[s]["media"][a] for a in V0S)] for s in ("test", "val")}
    return t, res


def _n(x, d=3, s=False):
    return (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",").replace("-", "−")


def _ic(v):
    m = "" if v[1] <= 0 <= v[2] else " *"
    return f"{_n(v[0], 3, True)} [{_n(v[1], 3, True)}, {_n(v[2], 3, True)}]{m}"


def markdown(res: dict) -> str:
    lin = ["# Fase 4b: ¿la diferencia entre versiones supera el azar del pre-entrenamiento?", "",
           ("Media de 3 semillas de ajuste fino por pre-entrenamiento, métrica principal de cada tarea. `v0 s0` es el pre-entrenado "
            "recomendado de v0 (el de la fase 4); `v0 s1` y `v0 s2`, los otros dos. `*` = el IC pareado excluye el cero."), "",
           "| Tarea | Muestra | v0 s0 | v0 s1 | v0 s2 | rango v0 | v1 | v1.1 |", "|---|---|---|---|---|---|---|---|"]
    for t, r in res.items():
        for s in ("test", "val"):
            m, g = r[s]["media"], r["rango_v0"][s]
            lin.append(f"| {t.upper()} ({r['metrica'].upper().replace('_', ' ')}) | {s} | " + " | ".join(_n(m[n]) for n in V0S)
                       + f" | {_n(g[1] - g[0])} | {_n(m['v1'])} | {_n(m['v1.1'])} |")
    lin += ["", "## Diferencias pareadas [IC 95 %]", "",
            "| Tarea | Muestra | Comparación | Diferencia |", "|---|---|---|---|"]
    for t, r in res.items():
        for s in ("test", "val"):
            for k, v in r[s]["dif"].items():
                lin.append(f"| {t.upper()} | {s} | {k} | {_ic(v)} |")
    lin += ["", "## Criterio del plan", "",
            "La versión con huecos supera el azar del pre-entrenamiento si su media queda por encima de las de los tres v0, en test y en validación.", "",
            "| Tarea | Versión | ¿Sobre los 3 v0 en test? | ¿En validación? | Menor margen (test / val) | Veredicto |", "|---|---|---|---|---|---|"]
    for t, r in res.items():
        for v, c in r["criterio"].items():
            lin.append(f"| {t.upper()} | {v} | {'sí' if c['test'] else 'no'} | {'sí' if c['val'] else 'no'} | "
                       f"{_n(c['menor_margen']['test'], 3, True)} / {_n(c['menor_margen']['val'], 3, True)} | "
                       f"{'supera el azar' if c['supera'] else 'no se distingue del azar'} |")
    lin += ["", "## Por semilla de ajuste (test)", "", "| Tarea | Modelo | s0 | s1 | s2 |", "|---|---|---|---|---|"]
    for t, r in res.items():
        for n, v in r["test"]["por_semilla"].items():
            lin.append(f"| {t.upper()} | {n} | " + " | ".join(_n(x, 4) for x in v) + " |")
    return "\n".join(lin) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tareas", nargs="+", default=["t1", "t3", "t4", "t2c"], choices=list(cv.TAREA))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--salida", type=Path, default=INFORMES / "fase4")
    a = ap.parse_args(argv)
    with Pool(min(a.procesos, len(a.tareas))) as pool:
        res = dict(pool.imap(tarea, [(t, a.bootstrap) for t in a.tareas]))
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "fase4b.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    texto = markdown(res)
    (a.salida / "fase4b.md").write_text(texto)
    print(texto)


if __name__ == "__main__":
    main()
