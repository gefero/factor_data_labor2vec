"""Figuras propias de `informes/resumen_v0_formato_life2vec.md` (las demás son las del manuscrito).

    cd v0 && PYTHONPATH=src .venv/bin/python scripts/figuras_resumen_life2vec.py

Escribe en `informes/figuras/` (PNG a 300 dpi y PDF):
- `resumen_paper_vs_v0`: margen del transformer sobre cada línea de base, paper (mortalidad) contra T1 y T3.
- `resumen_semillas_pre`: los tres pre-entrenados de v0 (fase 4b) contra el GRU y la mejor línea de base con tiempo.
- `resumen_veredictos`: esquema de qué afirmaciones del paper se replican en v0.

Los números están copiados de los informes (fase6.md, fase6b.md, fase8.md, informe_final.md 3.8 y
v1_1/informes/fase4/fase4b.md); no se recalcula nada. Usa el estilo de `labor2vec.analisis.figuras_manuscrito`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from labor2vec.analisis.figuras_manuscrito import (ANCHO, AZUL, COMA, EJE, GRILLA, NARANJA, TENUE, TINTA, TINTA_2, coma,
                                                   guardar)
from labor2vec.utiles.rutas import INFORMES

SALIDA = INFORMES / "figuras"
GRIS_PAPER = "#898781"


def figura_paper_vs_v0(salida: Path) -> None:
    """Margen del transformer sobre GRU, FFNN y logística: en AUL (diferencia) y en C-MCC (relativo)."""
    comparadores = ["GRU", "FFNN", "Logística"]
    # AUL del transformer menos AUL del comparador (informe_final.md 3.8).
    aul = {"Paper · mortalidad": [0.011, 0.023, 0.110],
           "v0 · T1 sale del registro": [0.003, 0.011, 0.002],
           "v0 · T3 cambio de rama": [0.023, 0.038, 0.040]}
    # C-MCC del transformer sobre el del comparador, en % (idem).
    mcc = {"Paper · mortalidad": [12, 21, 177],
           "v0 · T1 sale del registro": [-2, -3, -10],
           "v0 · T3 cambio de rama": [17, 36, 27]}
    estilo = {"Paper · mortalidad": (GRIS_PAPER, "s"), "v0 · T1 sale del registro": (NARANJA, "o"),
              "v0 · T3 cambio de rama": (AZUL, "D")}
    desplaz = {"Paper · mortalidad": -0.22, "v0 · T1 sale del registro": 0.0, "v0 · T3 cambio de rama": 0.22}

    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 62 / 25.4), sharey=True)
    for ax, datos, titulo, xlabel, fmt, tope in (
            (ejes[0], aul, "a   Diferencia de AUL", "AUL transformer − AUL comparador", lambda v: coma(v, 3), None),
            (ejes[1], mcc, "b   Ventaja relativa en C-MCC", "C-MCC transformer / comparador − 1 (%)",
             lambda v: f"{v:+d} %", 60)):
        for nombre, vals in datos.items():
            color, marca = estilo[nombre]
            for i, v in enumerate(vals):
                y = i + desplaz[nombre]
                x = min(v, tope) if tope else v
                ax.plot([0, x], [y, y], color=color, lw=1.2, solid_capstyle="round", zorder=2)
                ax.plot(x, y, marker=marca, ms=5, color=color, mec="white", mew=0.8, zorder=3)
                if tope and v > tope:
                    ax.annotate(f"{v} % →", (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                                fontsize=6, color=TINTA_2)
        ax.axvline(0, color=EJE, lw=0.8, zorder=1)
        ax.set_title(titulo, loc="left")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRILLA, lw=0.5)
        ax.set_axisbelow(True)
        if tope:
            ax.set_xlim(-15, tope + 22)
        else:
            ax.xaxis.set_major_formatter(COMA)
            ax.set_xlim(-0.01, 0.125)
    ejes[0].set_yticks(range(3), [f"contra {c}" for c in comparadores])
    ejes[0].invert_yaxis()
    ejes[0].tick_params(axis="y", length=0)
    ejes[1].tick_params(axis="y", length=0)
    manijas = [Line2D([], [], color=c, marker=m, lw=1.2, ms=5, mec="white", label=n) for n, (c, m) in estilo.items()]
    fig.legend(handles=manijas, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar(fig, salida, "resumen_paper_vs_v0")


def figura_semillas_pre(salida: Path) -> None:
    """Fase 4b: v0 s0/s1/s2 (media de 3 ajustes, test) contra GRU y la mejor línea de base con tiempo."""
    # (título, métrica, [s0, s1, s2], rango sin redondear (fase4b.md), GRU, mejor con tiempo, su nombre)
    tareas = [
        ("T1 · sale del registro", "AUL", [0.619, 0.617, 0.611], 0.007, 0.616, 0.634, "logística + tiempo"),
        ("T3 · cambio de rama", "AUL", [0.725, 0.728, 0.730], 0.005, 0.702, 0.731, "logística + tiempo"),
        ("T4 · cambio de tamaño", "AUC macro", [0.772, 0.777, 0.777], 0.004, 0.746, 0.741, "estado + tiempo"),
        ("T2c · dirección del salario", "AUC macro", [0.741, 0.743, 0.741], 0.002, 0.707, 0.677, "mejor + tiempo"),
    ]
    fig, ejes = plt.subplots(len(tareas), 1, figsize=(ANCHO * 0.8, 80 / 25.4))
    for ax, (titulo, metrica, semillas, rango, gru, tiempo, nombre_t) in zip(ejes, tareas):
        valores = semillas + [gru, tiempo]
        lo, hi = min(valores) - 0.006, max(valores) + 0.006
        ax.set_xlim(lo, hi)
        ax.set_ylim(-1, 1)
        ax.axvspan(min(semillas), max(semillas), color="#cde2fb", lw=0, zorder=0)
        for i, v in reversed(list(enumerate(semillas))):  # s0 al final, arriba (en T2c empata con s2)
            ax.plot(v, 0, "o", ms=6, color=AZUL if i else "#0d366b", mec="white", mew=0.8, zorder=3 + (i == 0))
        cerca = abs(gru - tiempo) < (hi - lo) * 0.25
        for x, etiqueta in ((gru, "GRU"), (tiempo, nombre_t)):
            ax.plot(x, 0, marker="|", ms=14, mew=1.6, color=TINTA_2, zorder=2)
            ha = "center" if not cerca else ("left" if x == max(gru, tiempo) else "right")
            ax.annotate(f"{etiqueta} {coma(x, 3)}", (x, 0), xytext=(0, 9), textcoords="offset points",
                        ha=ha, fontsize=6, color=TINTA_2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(COMA)
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(f"{titulo} ({metrica}) · rango entre los 3 pre-entrenados: {coma(rango, 3)}", loc="left",
                     fontsize=7)
        ax.grid(axis="x", color=GRILLA, lw=0.5)
        ax.set_axisbelow(True)
    manijas = [Line2D([], [], marker="o", ls="", color="#0d366b", mec="white", ms=6, label="v0 s0 (el de todo el informe)"),
               Line2D([], [], marker="o", ls="", color=AZUL, mec="white", ms=6, label="v0 s1 y s2"),
               Line2D([], [], marker="|", ls="", color=TINTA_2, ms=10, mew=1.6, label="líneas de base")]
    fig.legend(handles=manijas, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2)
    guardar(fig, salida, "resumen_semillas_pre")


VEREDICTOS = {  # texto, color del fondo, color del borde, ícono
    "sí": ("Se replica", "#e3f4e3", "#0ca30c", "✓"),
    "medias": ("A medias", "#fef1d4", "#c98a00", "≈"),
    "no": ("No se replica", "#f8dcdc", "#d03b3b", "✗"),
    "nc": ("No comparable", "#efeeea", "#898781", "–"),
}

FILAS = [  # sección del paper, lo que dice el paper, lo que da v0, veredicto
    ("2.1 Eventos y secuencias", "Registros diarios de trabajo y salud,\n6 M personas, miles de tokens",
     "MLER mensual, 1 fuente, 5 atributos,\n575.642 personas, 519 tokens", "nc"),
    ("2.2 Pre-entrenamiento", "MLM + SOP; «perplejidad total» 1,83-2,04",
     "Perplejidad MLM 4,73 (frecuencias 81,4);\nAUC SOP 0,865; 3 semillas estables", "nc"),
    ("2.3 Tarea principal", "Mortalidad: C-MCC +12 % sobre RNN,\nlogística muy abajo",
     "T1 salida: empate con GRU, FFNN y\nlogística (C-MCC −2 % a −10 %)", "no"),
    ("2.3 Tarea ordinal", "Personalidad: RNN casi igual\nque life2vec", "T2 quintil: GRU igual; persistencia\nya da 0,822",
     "sí"),
    ("2.3 Tareas extra", "Emigración (SI)", "T3 y T4: gana a todos (+17 % y +36 %\nC-MCC en T3); empata en T3d", "sí"),
    ("2.4 Conceptos: orden", "100 niveles de ingreso ordenados;\naños vecinos contiguos",
     "Salario 1,00 vs 0,10 al azar;\naños 0,95 vs 0,08 (herradura global)", "sí"),
    ("2.4 Conceptos: grupos", "Grupos nítidos por ICD-10 e ISCO-08", "Sector 0,41 vs 0,22; región 0,49 vs 0,15", "medias"),
    ("2.4 Conceptos: robustez", "3 modelos parecidos; sin hubs", "Spearman 0,72 entre semillas;\nsí hay hubs (ramas a 2 dígitos)",
     "medias"),
    ("2.5 Mapa de personas", "Continuo de la probabilidad\nde muerte", "Ordenado por salario, rama, tamaño;\ncasi no por el resultado",
     "no"),
    ("2.5 TCAV", "Conceptos separados del azar", "Degenerado (puntajes 0 o 1, signo\ncambia con la capa)", "no"),
    ("Controles (no están\nen el paper)", "—", "Con 20 variables de tiempo la logística\ngana T1, empata T3; T4 +0,03", "nc"),
]


def figura_veredictos(salida: Path) -> None:
    n = len(FILAS)
    alto_fila = 0.62
    fig = plt.figure(figsize=(ANCHO, (n * alto_fila + 0.9) * 0.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(n * alto_fila + 0.75, -0.05)
    ax.axis("off")
    cols = [(0.5, "Sección del paper"), (19, "Paper (life2vec, Dinamarca)"), (49, "labor2vec v0 (MLER, Argentina)"),
            (82, "Veredicto")]
    for x, t in cols:
        ax.text(x, 0.25, t, fontsize=7, fontweight="bold", color=TINTA, va="center")
    ax.plot([0.5, 99.5], [0.55, 0.55], color=EJE, lw=0.8)
    for i, (seccion, paper, v0, clave) in enumerate(FILAS):
        y = 0.55 + alto_fila * (i + 0.5)
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0.3, y - alto_fila / 2), 99.4, alto_fila, color="#f6f6f3", lw=0, zorder=0))
        ax.text(0.8, y, seccion, fontsize=6.3, color=TINTA, va="center", fontweight="bold")
        ax.text(19, y, paper, fontsize=6, color=TINTA_2, va="center", linespacing=1.15)
        ax.text(49, y, v0, fontsize=6, color=TINTA, va="center", linespacing=1.15)
        texto, fondo, borde, icono = VEREDICTOS[clave]
        ax.add_patch(FancyBboxPatch((82, y - 0.2), 16.5, 0.4, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=fondo, ec=borde, lw=0.8, mutation_aspect=0.05))
        ax.text(83.2, y, f"{icono}  {texto}", fontsize=6.3, color=TINTA, va="center", fontweight="bold")
    ax.text(0.8, n * alto_fila + 0.65,
            "Datos y tareas distintos: se compara el patrón (orden entre modelos, estructura), no los valores.",
            fontsize=5.8, color=TENUE, va="center", style="italic")
    guardar(fig, salida, "resumen_veredictos")


if __name__ == "__main__":
    figura_paper_vs_v0(SALIDA)
    figura_semillas_pre(SALIDA)
    figura_veredictos(SALIDA)
