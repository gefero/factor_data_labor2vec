"""Fase 4 de v1.1: detalle que acompaña a `comparar_versiones.py` para el informe `informes/fase4.md`.

    PYTHONPATH=src ../v0/.venv/bin/python scripts/fase4_detalle.py [--tareas t1 ...] [--bootstrap 1000] [--procesos 4]

No reemplaza a `comparar_versiones.py` (tablas principales): agrega lo que esas tablas no traen. Por tarea:
- métrica principal de cada semilla, en test y en validación, y las métricas secundarias (media de semillas);
- diferencias pareadas entre los tres transformers y contra la mejor línea de base tabular en TODAS las métricas, en test y
  en validación (¿la diferencia de test se repite en personas distintas?), con IC por bootstrap estratificado;
- en T1, lo mismo con la etiqueta `y_2021`;
- firmeza frente al ruido de semilla: pares de semillas a favor (de 9) y error estándar entre semillas;
- parecido entre las predicciones de dos semillas de una versión y de dos versiones;
- nivel de la métrica principal y prevalencia por grupo de fracción de meses sin registro;
- entrenamiento de cada corrida (épocas, mejor época de validación, velocidad, memoria, duración).
Escribe `informes/fase4/detalle.json`. Los IC usan otra secuencia aleatoria que `comparar_versiones.py`: las diferencias
puntuales coinciden y los extremos pueden diferir en la tercera cifra.
"""

import argparse
import csv
import itertools
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import comparar_versiones as cv

from labor2vec.tareas import metricas
from labor2vec.tareas.evaluar import leer
from labor2vec.utiles.rutas import INFORMES, RAIZ

VERSIONES = {"v0": "Transformer v0", "v1": "Transformer v1", "v1.1": "Transformer v1.1"}
NEURONALES = [*VERSIONES.values(), "GRU v0", "GRU con huecos", "Sin pre-entrenar v0", "Sin pre-entrenar con huecos"]
PARES = [("v1 − v0", "v0", "v1"), ("v1.1 − v0", "v0", "v1.1"), ("v1.1 − v1", "v1", "v1.1"),
         ("v0 − tabular", "tab", "v0"), ("v1 − tabular", "tab", "v1"), ("v1.1 − tabular", "tab", "v1.1")]
DIRS = (cv.V0_RUNS, RAIZ / "runs", RAIZ / "runs" / "v1pre")


def carpetas(t: str) -> dict:
    """{nombre: [carpetas con predicciones de test]} de la tarea."""
    out = {}
    for nombre, (base, patron) in cv.modelos(t, *DIRS).items():
        cs = sorted(p for p in base.glob(patron) if (p / "predicciones_test.parquet").exists())
        if cs:
            out[nombre] = cs
    return out


def _f(K: int):
    return (lambda y, p: metricas.todas(y, p)) if K == 2 else metricas.multiclase


def pareado(y, P: dict, K: int, n: int, semilla: int) -> dict:
    """Bootstrap estratificado por clase, la misma muestra para todos los modelos. `P` = {clave: [predicciones por semilla]}.
    Devuelve {"modelos": {clave: {métrica: [media, lo, hi]}}, "diferencias": {par: {métrica: [dif, lo, hi]}}}."""
    f = _f(K)
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(semilla)
    por_clase = [np.flatnonzero(y == k) for k in np.unique(y)]

    def medias(idx):
        out = {}
        for c, ps in P.items():
            r = [f(y[idx], p[idx]) for p in ps]
            out[c] = {k: float(np.mean([x[k] for x in r])) for k in r[0]}
        return out

    base = medias(np.arange(len(y)))
    reps = [medias(np.concatenate([rng.choice(c, len(c)) for c in por_clase])) for _ in range(n)]
    ks = list(next(iter(base.values())))
    res = {"modelos": {}, "diferencias": {}}
    for c in P:
        res["modelos"][c] = {k: [base[c][k], *np.nanpercentile([r[c][k] for r in reps], [2.5, 97.5]).tolist()] for k in ks}
    for nombre, a, b in PARES:
        if a in P and b in P:
            res["diferencias"][nombre] = {
                k: [base[b][k] - base[a][k], *np.nanpercentile([r[b][k] - r[a][k] for r in reps], [2.5, 97.5]).tolist()]
                for k in ks}
    return res


def _rangos(x):
    return metricas._rangos(np.asarray(x, dtype=np.float64))


def parecido(preds: dict, K: int) -> dict:
    """Parecido entre predicciones. Binaria: correlación de Spearman del puntaje. Multiclase: fracción de personas con la
    misma clase más probable. Media sobre los pares de semillas (dentro de una versión o entre dos versiones)."""
    def s(a, b):
        if K == 2:
            return float(np.corrcoef(_rangos(a["p"]), _rangos(b["p"]))[0, 1])
        return float((a["P"].argmax(1) == b["P"].argmax(1)).mean())
    out = {}
    for v, nombre in VERSIONES.items():
        out[f"{v} entre semillas"] = float(np.mean([s(a, b) for a, b in itertools.combinations(preds[nombre], 2)]))
    for a, b in itertools.combinations(VERSIONES, 2):
        out[f"{a} con {b}"] = float(np.mean([s(x, z) for x in preds[VERSIONES[a]] for z in preds[VERSIONES[b]]]))
    return out


def semillas(por_semilla: dict) -> dict:
    """Firmeza de cada diferencia entre versiones frente al ruido de re-entrenar (3 semillas por versión)."""
    out = {}
    for nombre, a, b in PARES[:3]:
        A, B = np.array(por_semilla[VERSIONES[a]]), np.array(por_semilla[VERSIONES[b]])
        d = B.mean() - A.mean()
        ee = float(np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B)))
        out[nombre] = {"dif": float(d), "pares_a_favor": int(sum(x > z for x in B for z in A)), "pares": len(A) * len(B),
                       "rangos_separados": bool(B.min() > A.max() or A.min() > B.max()),
                       "ancho_rango_mayor": float(max(np.ptp(A), np.ptp(B))), "ee_semillas": ee,
                       "dif_sobre_ee": float(d / ee) if ee > 0 else None}
    return out


def entrenamiento(carpeta: Path, monitor: str) -> dict:
    """Épocas, mejor época de validación, velocidad y memoria de una corrida, de su `metrics.csv` y su `.out`."""
    filas = []
    for f in sorted(carpeta.glob("logs/version_*/metrics.csv")):
        with open(f) as g:
            filas += list(csv.DictReader(g))
    col = f"val/{monitor}"
    val = [(int(r["epoch"]), float(r[col])) for r in filas if r.get(col)]
    num = lambda k: [float(r[k]) for r in filas if r.get(k)]
    out = {"epocas": max(e for e, _ in val) + 1 if val else None, "versiones_log": len(list(carpeta.glob("logs/version_*")))}
    if val:
        e, m = max(val, key=lambda x: x[1])
        out.update(mejor_epoca=e + 1, mejor_val=m)
    for k, n in (("perf/seq_s", "seq_s"), ("perf/tokens_s", "tokens_s"), ("perf/mem_pico_gib", "mem_gib")):
        if num(k):
            out[n] = float(np.max(num(k)) if n == "mem_gib" else np.mean(num(k)))
    for f in (RAIZ / "logs").glob("ajustar-*.out"):
        m = re.search(r"listo en (\d+) s; época (\d+), paso (\d+); \S*/runs/(\S+)", f.read_text(errors="ignore"))
        if m and (RAIZ / "runs" / m.group(4)).resolve() == carpeta.resolve():
            out["segundos"] = int(m.group(1))
    return out


def tarea(args) -> tuple[str, dict]:
    t, n_boot, frac_por_id = args
    _, etiqueta, K, principal = cv.TAREA[t]
    cs = carpetas(t)
    f1 = cv.funcion(principal, K)
    res = {"n": {}, "metrica": principal}
    test = {n: [leer(c, "test") for c in v] for n, v in cs.items()}
    # la mejor tabular se elige como en comparar_versiones: media de semillas de la métrica principal en test
    tab = {n: float(np.mean([f1(x[etiqueta].astype(int), cv._p(x, K)) for x in test[n]])) for n in cs if n in cv.TABULARES}
    mejor = max(tab, key=tab.get)
    res["mejor_tabular"] = mejor
    monitor = principal
    res["entrenamiento"] = {n: [entrenamiento(c, monitor) | {"corrida": c.name} for c in cs[n]] for n in NEURONALES if n in cs}
    for split in ("test", "val"):
        preds = test if split == "test" else {n: [leer(c, "val") for c in v] for n, v in cs.items()}
        ids = [tuple(x["id_trabajador"]) for v in preds.values() for x in v]
        assert all(i == ids[0] for i in ids), f"{t} {split}: no son las mismas personas"
        etiquetas = [etiqueta] + (["y_2021"] if t == "t1" else [])
        r = {}
        for e in etiquetas:
            y = next(iter(preds.values()))[0][e].astype(int)
            res["n"][f"{split}:{e}"] = {"n": len(y), "clases": np.bincount(y, minlength=K).tolist()}
            por_semilla = {n: [float(f1(y, cv._p(x, K))) for x in preds[n]] for n in preds if n in NEURONALES or n == mejor}
            P = {v: [cv._p(x, K) for x in preds[n]] for v, n in VERSIONES.items()}
            P["tab"] = [cv._p(x, K) for x in preds[mejor]]
            f = _f(K)
            otros = {n: {k: float(np.mean([f(y, cv._p(x, K))[k] for x in preds[n]])) for k in f(y, cv._p(preds[n][0], K))}
                     for n in NEURONALES[3:] if n in preds}  # GRU y sin pre-entrenar: valor puntual, sin IC
            r[e] = {"por_semilla": por_semilla, "semillas": semillas(por_semilla), "otros": otros,
                    **pareado(y, P, K, n_boot, semilla=3)}
        res[split] = r
    # sólo test: parecido entre predicciones y niveles por grupo de huecos
    y = test[VERSIONES["v0"]][0][etiqueta].astype(int)
    res["parecido"] = parecido(test, K)
    frac = np.array([frac_por_id[int(i)] for i in test[VERSIONES["v0"]][0]["id_trabajador"]])
    grupos = {}
    for i, g in enumerate(cv.GRUPOS):
        m = (frac >= cv.CORTES[i]) & (frac < cv.CORTES[i + 1])
        d = {"n": int(m.sum()), "clases": np.bincount(y[m], minlength=K).tolist()}
        if m.sum() and len(np.unique(y[m])) == K:
            d["nivel"] = {v: float(np.mean([f1(y[m], cv._p(x, K)[m]) for x in test[n]])) for v, n in VERSIONES.items()}
            d["nivel"]["tab"] = float(np.mean([f1(y[m], cv._p(x, K)[m]) for x in test[mejor]]))
        grupos[g] = d
    res["por_huecos"] = grupos
    return t, res


def corridas_md(res: dict) -> str:
    """Anexo `corridas.md`: una fila por corrida de ajuste fino (las 64 de la fase 4 y sus pares de v0)."""
    def c(x, d=3):
        return f"{x:.{d}f}".replace(".", ",")
    lin = ["# Fase 4: las corridas una por una", "",
           ("Generado por `scripts/fase4_detalle.py` (datos en `detalle.json`). Una fila por corrida de ajuste fino: las 64 de "
            "la fase 4 (transformer v1 y v1.1, GRU y transformer sin pre-entrenar con huecos) y sus 43 pares de v0. «Mejor "
            "época» es la de mejor métrica de validación: es el modelo que se guarda y con el que se predice. «Val» y «Test» "
            "son la métrica principal de la tarea calculada sobre las predicciones guardadas. «Minutos» es el tiempo de "
            "entrenamiento que informa el script; las corridas de v0 no lo tienen porque sus registros de Slurm no están en "
            "esta carpeta."), ""]
    for t, r in res.items():
        e = "y_2019" if t == "t1" else "y"
        lin += [f"## {t.upper()} ({r['metrica'].upper().replace('_', ' ')})", "",
                "| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |", "|---|---|---|---|---|---|---|---|"]
        for m, rs in r["entrenamiento"].items():
            base = "v0/runs/" if m.endswith("v0") else "v1_1/runs/v1pre/" if m == "Transformer v1" else "v1_1/runs/"
            for i, x in enumerate(rs):
                mins = c(x["segundos"] / 60, 0) if "segundos" in x else "—"
                lin.append(f"| {m} | `{base}{x['corrida']}` | {x['epocas']} | {x['mejor_epoca']} | "
                           f"{c(r['val'][e]['por_semilla'][m][i])} | {c(r['test'][e]['por_semilla'][m][i])} | {c(x['seq_s'], 0)} | {mins} |")
        lin.append("")
    return "\n".join(lin)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tareas", nargs="+", default=list(cv.TAREA), choices=list(cv.TAREA))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--salida", type=Path, default=INFORMES / "fase4")
    ap.add_argument("--solo-anexo", action="store_true", help="rehace `corridas.md` desde un `detalle.json` ya calculado")
    a = ap.parse_args(argv)
    if a.solo_anexo:
        (a.salida / "corridas.md").write_text(corridas_md(json.loads((a.salida / "detalle.json").read_text())))
        return
    ids = np.unique(np.concatenate([leer(carpetas(t)[VERSIONES["v0"]][0])["id_trabajador"] for t in a.tareas]))
    frac = dict(zip(ids.tolist(), cv.fraccion_huecos(ids).tolist()))
    with Pool(min(a.procesos, len(a.tareas))) as pool:
        res = dict(pool.imap(tarea, [(t, a.bootstrap, frac) for t in a.tareas]))
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "detalle.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (a.salida / "corridas.md").write_text(corridas_md(res))
    print(f"escrito {a.salida / 'detalle.json'} y corridas.md")


if __name__ == "__main__":
    main()
