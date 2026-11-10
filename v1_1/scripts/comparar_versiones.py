"""Fase 4 de v1.1: compara v0, v1 y v1.1 en las tareas, sobre las mismas personas de test.

    PYTHONPATH=src ../v0/.venv/bin/python scripts/comparar_versiones.py [--tareas t1 t2 ...] [--bootstrap 1000]

Plan: `plans/PLAN_v1_1_fase4.md`. Lee las predicciones de test (`predicciones_test.parquet`) de:
- v0: `../v0/runs/<corrida>` (transformer, GRU, sin pre-entrenar y líneas de base tabulares);
- v1.1: `runs/<corrida>` (transformer; el GRU y el sin pre-entrenar con huecos, que no dependen del pre-entrenamiento);
- v1: `runs/v1pre/<corrida>` (transformer ajustado desde el pre-entrenado de v1).
Por tarea: métrica principal y secundarias de cada modelo (media de semillas, IC por bootstrap y rango entre semillas),
diferencias pareadas con IC entre versiones y contra la mejor línea de base tabular, y las mismas diferencias por grupos
de fracción de meses sin registro de la persona (como en `diagnostico_pre.py`). Escribe `informes/fase4/<tarea>.md` y
`informes/fase4/resumen.json`. Se puede correr con resultados parciales: lo que falta se omite.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from labor2vec.tareas import metricas
from labor2vec.tareas.evaluar import leer
from labor2vec.utiles.rutas import CORPUS, INFORMES, RAIZ, T1, TAREAS

V0_RUNS = RAIZ.parent / "v0" / "runs"
CORTES = [0, 1e-9, 0.1, 0.3, 0.5, 0.7, 1.0001]
GRUPOS = ["ninguno", "hasta 10 %", "10-30 %", "30-50 %", "50-70 %", "70-100 %"]

# tarea -> (tabla, etiqueta, K (2 = binaria), métrica principal)
TAREA = {
    "t1": (T1, "y_2019", 2, "aul"),
    "t2": (TAREAS / "t2.parquet", "y", 5, "qwk"),
    "t3": (TAREAS / "t3.parquet", "y", 2, "aul"),
    "t4": (TAREAS / "t4.parquet", "y", 3, "auc_macro"),
    "t2c": (TAREAS / "t2c.parquet", "y", 3, "auc_macro"),
    "t3d": (TAREAS / "t3d.parquet", "y", 6, "auc_macro"),
    "t4c": (TAREAS / "t4c.parquet", "y", 2, "aul"),
}
TABULARES = {"FFNN": "tab/ffnn_s*", "Logística": "tab/logistica", "Logística con estado": "tab/logistica_estado",
             "Tabla de vida": "tab/tabla_vida", "FFNN con tiempo": "tabt/ffnn_t_s*", "Logística con tiempo": "tabt/logistica_t",
             "Logística con estado y tiempo": "tabt/logistica_estado_t"}


def modelos(t: str, v0: Path, v11: Path, v1: Path) -> dict:
    """{nombre: (carpeta de runs, patrón)}; el transformer de T1 se llama `t1_l2v_lr0001*` como en v0."""
    l2v = "t1_l2v_lr0001*" if t == "t1" else f"{t}_l2v_s*"
    m = {"Transformer v0": (v0, l2v), "Transformer v1": (v1, l2v), "Transformer v1.1": (v11, l2v),
         "GRU v0": (v0, f"{t}_gru_s*"), "GRU con huecos": (v11, f"{t}_gru_s*"),
         "Sin pre-entrenar v0": (v0, f"{t}_scratch_s*"), "Sin pre-entrenar con huecos": (v11, f"{t}_scratch_s*")}
    m.update({n: (v0, f"{t}_{p}") for n, p in TABULARES.items()})
    return m


# (nombre, A, B): se informa B − A
COMPARACIONES = [
    ("Transformer v1.1 − v0", "Transformer v0", "Transformer v1.1"),
    ("Transformer v1 − v0", "Transformer v0", "Transformer v1"),
    ("Transformer v1.1 − v1", "Transformer v1", "Transformer v1.1"),
    ("GRU con huecos − GRU v0", "GRU v0", "GRU con huecos"),
    ("Sin pre-entrenar con huecos − v0", "Sin pre-entrenar v0", "Sin pre-entrenar con huecos"),
    ("Pre-entrenamiento v0 (transformer − sin pre-entrenar)", "Sin pre-entrenar v0", "Transformer v0"),
    ("Pre-entrenamiento v1 (transformer − sin pre-entrenar con huecos)", "Sin pre-entrenar con huecos", "Transformer v1"),
    ("Pre-entrenamiento v1.1 (transformer − sin pre-entrenar con huecos)", "Sin pre-entrenar con huecos", "Transformer v1.1"),
    ("Transformer v0 − mejor tabular", "mejor tabular", "Transformer v0"),
    ("Transformer v1 − mejor tabular", "mejor tabular", "Transformer v1"),
    ("Transformer v1.1 − mejor tabular", "mejor tabular", "Transformer v1.1"),
]
# las que se desagregan por fracción de meses sin registro
POR_HUECOS = ["Transformer v1.1 − v0", "Transformer v1 − v0", "Transformer v1.1 − v1", "GRU con huecos − GRU v0"]


def funcion(principal: str, K: int):
    """f(y, p) de la métrica principal; `p` es el vector (binaria) o la matriz (n, K)."""
    if principal == "aul":
        return metricas.aul
    if principal == "qwk":
        return lambda y, P: metricas.qwk(y, P.argmax(1), K)
    return lambda y, P: float(np.nanmean([metricas.auc(y == c, P[:, c]) for c in range(K)]))


def cargar(t: str, dirs: tuple[Path, Path, Path]) -> dict:
    """{nombre: [predicciones (dict) por semilla]} de lo que exista; todas sobre los mismos trabajadores."""
    out = {}
    for nombre, (base, patron) in modelos(t, *dirs).items():
        carpetas = sorted(p for p in base.glob(patron) if (p / "predicciones_test.parquet").exists())
        if carpetas:
            out[nombre] = [leer(c) for c in carpetas]
    ids = {f"{n} (semilla {k})": tuple(x["id_trabajador"]) for n, v in out.items() for k, x in enumerate(v)}
    distintos = {n for n, i in ids.items() if i != next(iter(ids.values()))}
    assert not distintos, f"{t}: no son las mismas personas de test: {sorted(distintos)}"
    return out


def _p(pred: dict, K: int) -> np.ndarray:
    return pred["p"] if K == 2 else pred["P"]


def comparar(t: str, preds: dict, frac: np.ndarray | None, n_boot: int = 1000) -> dict:
    """Tablas de una tarea. `frac` = fracción de meses sin registro de cada persona, alineada con los ids ordenados."""
    _, etiqueta, K, principal = TAREA[t]
    f = funcion(principal, K)
    y = next(iter(preds.values()))[0][etiqueta].astype(int)
    res = {"tarea": t, "n": len(y), "metrica": principal, "modelos": {}, "comparaciones": {}, "por_huecos": {}}
    for nombre, ps in preds.items():
        p = [_p(x, K) for x in ps]
        boot = metricas.bootstrap(y.astype(bool), p, n_boot, semilla=1) if K == 2 else metricas.bootstrap_multi(y, p, n_boot, semilla=1)
        por_semilla = [f(y, q) for q in p]
        res["modelos"][nombre] = {"semillas": len(p), "principal": boot[principal],
                                  "rango_semillas": [float(min(por_semilla)), float(max(por_semilla))],
                                  "por_semilla": [float(x) for x in por_semilla],
                                  "secundarias": {k: v for k, v in boot.items() if k != principal}}
    tab = {n: m["principal"][0] for n, m in res["modelos"].items() if n in TABULARES}
    mejor = max(tab, key=tab.get) if tab else None
    res["mejor_tabular"] = mejor
    alias = dict(preds)
    if mejor:
        alias["mejor tabular"] = preds[mejor]

    def dif(a, b, m=None):
        sel = np.ones(len(y), bool) if m is None else m
        pa, pb = [_p(x, K)[sel] for x in alias[a]], [_p(x, K)[sel] for x in alias[b]]
        d, lo, hi = metricas.bootstrap_diferencia(y[sel], pb, pa, f, n_boot, semilla=2)
        return {"dif": d, "ic": [lo, hi], "n": int(sel.sum())}

    for nombre, a, b in COMPARACIONES:
        if a in alias and b in alias:
            res["comparaciones"][nombre] = dif(a, b)
    if frac is not None:
        for nombre, a, b in COMPARACIONES:
            if nombre in POR_HUECOS and a in alias and b in alias:
                g = {}
                for i, grupo in enumerate(GRUPOS):
                    m = (frac >= CORTES[i]) & (frac < CORTES[i + 1])
                    # cada clase tiene que estar presente para que la métrica tenga sentido
                    g[grupo] = dif(a, b, m) if m.sum() and len(np.unique(y[m])) == K else {"n": int(m.sum())}
                res["por_huecos"][nombre] = g
    return res


def _ic(x) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def _d(c: dict) -> str:
    if "dif" not in c:
        return f"— (n = {c['n']:,})"
    marca = "" if c["ic"][0] <= 0 <= c["ic"][1] else " *"
    return f"{c['dif']:+.3f} [{c['ic'][0]:+.3f}, {c['ic'][1]:+.3f}]{marca}"


def markdown(r: dict) -> str:
    m = r["metrica"].upper().replace("_", " ")
    lin = [f"# {r['tarea'].upper()}: v0, v1 y v1.1", "",
           (f"Test n = {r['n']:,}. Métrica principal: {m}. Media de semillas con IC del 95 % por bootstrap estratificado; "
            "rango = mínimo y máximo entre semillas. `*` = el IC de la diferencia excluye el cero."), "",
           f"| Modelo | Semillas | {m} | Rango entre semillas |", "|---|---|---|---|"]
    for n, x in r["modelos"].items():
        rango = f"{x['rango_semillas'][0]:.3f}-{x['rango_semillas'][1]:.3f}" if x["semillas"] > 1 else "—"
        lin.append(f"| {n}{' (mejor tabular)' if n == r['mejor_tabular'] else ''} | {x['semillas']} | {_ic(x['principal'])} | {rango} |")
    lin += ["", "## Diferencias pareadas (B − A)", "", f"| Comparación | {m} | n |", "|---|---|---|"]
    lin += [f"| {n} | {_d(c)} | {c['n']:,} |" for n, c in r["comparaciones"].items()]
    if r["por_huecos"]:
        lin += ["", "## Por fracción de meses sin registro de la persona", "",
                "| Comparación | " + " | ".join(GRUPOS) + " |", "|---|" + "---|" * len(GRUPOS)]
        nombre0 = next(iter(r["por_huecos"]))
        lin.append("| n | " + " | ".join(f"{r['por_huecos'][nombre0][g]['n']:,}" for g in GRUPOS) + " |")
        lin += [f"| {n} | " + " | ".join(_d(g[k]) for k in GRUPOS) + " |" for n, g in r["por_huecos"].items()]
    return "\n".join(lin) + "\n"


def fraccion_huecos(ids: np.ndarray) -> np.ndarray:
    """Fracción de eventos sin registro en la historia con grilla hasta 2015-12 (= `frac_hueco` de diagnostico_pre)."""
    from labor2vec.tokens.datos import DatasetPretrain
    from labor2vec.tokens.documento import Opciones
    from labor2vec.tokens.vocabulario import Vocabulario
    vocab = Vocabulario.cargar(CORPUS / "vocabulario.parquet", CORPUS / "ramas.parquet")
    ds = DatasetPretrain(CORPUS / "eventos_test", vocab, Opciones(grilla=True, fin_ventana=239), augmentar=False)
    i = ds.indices
    n_emp = (ds.fin - ds.corpus.offsets[:-1])[i]
    n_hueco = ds._meses_sin_registro()[i]
    por_id = dict(zip(ds.corpus.id_trabajador[i].tolist(), (n_hueco / np.maximum(n_hueco + n_emp, 1)).tolist()))
    return np.array([por_id[int(x)] for x in ids])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tareas", nargs="+", default=list(TAREA), choices=list(TAREA))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--salida", type=Path, default=INFORMES / "fase4")
    a = ap.parse_args(argv)
    dirs = (V0_RUNS, RAIZ / "runs", RAIZ / "runs" / "v1pre")
    a.salida.mkdir(parents=True, exist_ok=True)
    resumen = {}
    for t in a.tareas:
        preds = cargar(t, dirs)
        if not preds:
            print(f"{t}: sin predicciones", file=sys.stderr)
            continue
        ids = next(iter(preds.values()))[0]["id_trabajador"]
        r = comparar(t, preds, fraccion_huecos(ids), a.bootstrap)
        resumen[t] = r
        texto = markdown(r)
        (a.salida / f"{t}.md").write_text(texto)
        print(texto, flush=True)
    (a.salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
