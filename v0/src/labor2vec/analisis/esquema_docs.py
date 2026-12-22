"""Esquema de labor2vec para Google Docs al 100 % (16 cm de ancho, texto de 6,5 a 9 puntos): `esquema_labor2vec_flujo`.

Una forma visual menos parecida a la Fig. 1 de life2vec que `esquema.py`: un recorrido de arriba abajo en cinco pasos
(trayectoria, evento, posiciones, documento completo, modelo y tareas).

El trabajador es el mismo ejemplo inventado de `esquema.py`, completado mes a mes (`eventos_ejemplo`): su documento se
arma con `construir_documento` y el vocabulario real, así que tokens, edad, posición y segmento son los que vería el
modelo. La figura original (`esquema_labor2vec`) no se toca. `--anexo` imprime el documento entero como tabla Markdown.

    python -m labor2vec.analisis.esquema_docs [--salida informes/figuras] [--anexo]
"""

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from labor2vec.analisis.esquema import (
    AZUL,
    AZUL_CLARO,
    AZUL_TABLA,
    GRIS,
    GRIS_OSC,
    MESES,
    NARANJA,
    NARANJA_CLARO,
    REL_A,
    REL_B,
    REL_C,
    caja,
    eventos,
    mes_idx,
    punteada,
)
from labor2vec.tokens.documento import (
    CICLO_SEGMENTOS,
    N_FONDO,
    Documento,
    Eventos,
    Opciones,
    construir_documento,
    dias_de_mes,
    edad_en_anios,
)
from labor2vec.tokens.vocabulario import Vocabulario
from labor2vec.utiles.rutas import INFORMES

ANCHO = 160  # mm: ancho útil de una página A4 o carta con márgenes de 2,5 cm
FNACIM = 1980
AZUL_SEL, MODELO = "#7fa6dc", "#5f7396"
TOKENS_EJEMPLO = ["REM_057", "TAM_3", "RAMA_5211", "PROV_14", "ANT_2", "[SEP]"]
# Meses que se muestran con sus posiciones (paso 3). Como en `esquema.py`, salvo 2013-03, que pasa a 2012-06.
SELECCION = [mes_idx(2003, 3), mes_idx(2005, 6), mes_idx(2008, 8), mes_idx(2011, 3), mes_idx(2012, 6),
             mes_idx(2014, 5), mes_idx(2015, 12)]
EVENTO_A = mes_idx(2005, 6)  # el evento que se abre en el paso 2


def etiqueta(m: int) -> str:
    return f"{MESES[m % 12]} {1996 + m // 12}"


# Valores inventados del ejemplo, mes a mes. Percentil salarial: interpolación lineal entre anclas (las de mayo a julio
# son las filas de las tablas de `esquema.py`). Atributos fijos por relación: (tramo de empleo, rama r34, provincia, tramo
# de inicio de la empresa); tramo 3 = 10 a 50, 2 = 50 a 200, 4 = hasta 10; inicio 2 = 2001-2005, 3 = 2006-2010,
# 4 = después de 2010.
ANCLAS_SALARIO = {
    "A": [(mes_idx(2003, 3), 50), (mes_idx(2005, 5), 56), (mes_idx(2005, 6), 57), (mes_idx(2005, 7), 57),
          (mes_idx(2008, 8), 62)],
    "B": [(mes_idx(2011, 3), 78), (mes_idx(2012, 5), 81), (mes_idx(2012, 6), 82), (mes_idx(2012, 7), 82),
          (mes_idx(2015, 12), 85)],
    "C": [(REL_C.start, 15), (REL_C.stop - 1, 15)],
}
ATRIBUTOS = {"A": (3, 5211, 14, 2),  # comercio minorista no especializado (alimentos)
             "B": (2, 6021, 14, 3),  # transporte automotor de cargas
             "C": (4, 7493, 14, 4)}  # limpieza de edificios
SEXO_VARON = 2


def eventos_ejemplo() -> tuple[Eventos, list[tuple[int, str]]]:
    """Los eventos del trabajador del ejemplo, en el orden del corpus (mes y, dentro del mes, relación más antigua)."""
    filas = eventos()
    def pct(m, rel):
        xs, ys = zip(*ANCLAS_SALARIO[rel])
        return int(np.floor(np.interp(m, xs, ys) + 0.5))
    inicio = {"A": REL_A.start, "B": REL_B.start, "C": REL_C.start}
    col = lambda f: np.array([f(m, r) for m, r in filas], dtype=np.int32)
    ev = Eventos(mes_idx=col(lambda m, r: m), pct_rem=col(pct), tramo=col(lambda m, r: ATRIBUTOS[r][0]),
                 r34=col(lambda m, r: ATRIBUTOS[r][1]), provi=col(lambda m, r: ATRIBUTOS[r][2]),
                 antig=col(lambda m, r: ATRIBUTOS[r][3]), nueva=col(lambda m, r: int(m == inicio[r])))
    return ev, filas


_CACHE: dict = {}


def documento_ejemplo() -> tuple[Documento, list[str], list[tuple[int, str]]]:
    """(documento, tokens como texto, [(mes, relación)] de cada evento), con `construir_documento` y el vocabulario real."""
    if not _CACHE:
        vocab = Vocabulario.cargar()
        ev, filas = eventos_ejemplo()
        doc = construir_documento(ev, SEXO_VARON, FNACIM, vocab, vocab.tablas(), Opciones(max_length=2560,
                                                                                        fin_ventana=239))
        textos = [vocab.tokens[i] for i in doc.tokens]
        assert len(doc) == N_FONDO + 6 * len(filas), "el documento del ejemplo no debería truncarse"
        _CACHE["doc"] = (doc, textos, filas)
    return _CACHE["doc"]


def tokens_de_evento(k: int) -> list[str]:
    _, textos, _ = documento_ejemplo()
    return textos[N_FONDO + 6 * k: N_FONDO + 6 * (k + 1)]


def posiciones(m: int, rel: str | None = None) -> tuple[int, int, int]:
    """(edad, días desde 1996-01-01, segmento) del evento del mes m (relación A o B si no se dice), leídos del documento.

    Se comprueba que coincidan con las funciones de posición usadas en `esquema.py`."""
    doc, _, filas = documento_ejemplo()
    rel = rel or next(r for mm, r in filas if mm == m and r != "C")
    k = filas.index((m, rel))
    i = N_FONDO + 6 * k
    valores = int(doc.edad[i]), int(doc.abspos[i]), int(doc.segmento[i])
    assert valores == (int(edad_en_anios(np.array([m]), FNACIM)[0]), int(dias_de_mes(np.array([m]))[0]),
                       CICLO_SEGMENTOS[k % len(CICLO_SEGMENTOS)]), (m, rel, valores)
    return valores


def miles(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def lienzo(alto: float):
    fig = plt.figure(figsize=(ANCHO / 25.4, alto / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, ANCHO)
    ax.set_ylim(0, alto)
    ax.axis("off")
    return fig, ax


def controlar(fig, ax, nombre: str) -> None:
    """Avisa de textos que se salen del lienzo o se pisan entre sí (cajas de texto en mm)."""
    fig.canvas.draw()
    inv, rend = ax.transData.inverted(), fig.canvas.get_renderer()
    cajas = [(t, t.get_window_extent(rend).transformed(inv)) for t in ax.texts if t.get_text().strip()]
    alto = ax.get_ylim()[1]
    for t, c in cajas:
        if c.x0 < -0.01 or c.x1 > ANCHO + 0.01 or c.y0 < -0.01 or c.y1 > alto + 0.01:
            print(f"  [{nombre}] fuera del lienzo: «{t.get_text()[:30]!r}»")
    for i, (t1, c1) in enumerate(cajas):
        for t2, c2 in cajas[i + 1:]:
            if c1.x0 < c2.x1 - 0.3 and c2.x0 < c1.x1 - 0.3 and c1.y0 < c2.y1 - 0.3 and c2.y0 < c1.y1 - 0.3:
                print(f"  [{nombre}] se pisan: «{t1.get_text()[:25]!r}» y «{t2.get_text()[:25]!r}»")


def fichas(ax, x: float, y: float, tokens, tam: float = 7.5, sep: float = 1.6, anchos=None) -> float:
    """Fichas de tokens en monoespaciada, centradas en y; con `anchos`, una por celda de ese ancho."""
    mm_letra = tam * 0.6 * 25.4 / 72
    for i, tok in enumerate(tokens):
        w = len(tok) * mm_letra + 2.4
        xc = x + w / 2 if anchos is None else x + sum(anchos[:i]) + anchos[i] / 2
        caja(ax, xc - w / 2, y - 2.6, w, 5.2, "#e9effa", ec=AZUL, lw=0.8, r=1.0, z=3)
        ax.text(xc, y, tok, ha="center", va="center", fontsize=tam, color=AZUL, fontweight="bold",
                family="monospace", zorder=4)
        if anchos is None:
            x += w + sep
    return x


# ------------------------------------------------------------------------------------------------------------------
# Recorrido de arriba abajo en cinco pasos


def paso(ax, y: float, n: int, texto: str, aclaracion: str = "") -> None:
    ax.add_patch(plt.Circle((3.2, y), 2.7, color=AZUL, zorder=3))
    ax.text(3.2, y, str(n), ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=4)
    t = ax.text(8, y, texto, ha="left", va="center", fontsize=9, fontweight="bold", color="black")
    if aclaracion:
        ax.figure.canvas.draw()
        caja_t = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
        ax.text(caja_t.x1 + 2, y, aclaracion, ha="left", va="center", fontsize=7.5, color=GRIS_OSC, style="italic")


def separador(ax, y: float) -> None:
    ax.plot([0.5, ANCHO - 0.5], [y, y], color="#dfe3ea", lw=0.8)


def paso_trayectoria(ax, y_top: float) -> float:
    """Paso 1: relaciones A, B y C como barras sobre los años; hueco sin registro; corte y período de la tarea."""
    paso(ax, y_top, 1, "La trayectoria registrada en la MLER", "(un trabajador inventado, nacido en 1980)")
    x0, x1, a0, a1 = 36, ANCHO - 4, 1996, 2020

    def x_de(m: float) -> float:
        return x0 + (m / 12) * (x1 - x0) / (a1 - a0)

    y_filas = [y_top - 11, y_top - 18.8, y_top - 26.6]
    y_eje = y_top - 30.8
    # período de la tarea y corte
    xc = x_de(mes_idx(2016, 1))
    ax.add_patch(Rectangle((xc, y_eje), x1 - xc, y_top - 5.5 - y_eje, fc=NARANJA_CLARO, ec="none", zorder=0))
    ax.text((xc + x1) / 2, (y_filas[0] + y_filas[1]) / 2, "período\nque se\npredice\n(2016-2019)", ha="center",
            va="center", fontsize=7, color="#7a4a0a", linespacing=1.15)
    punteada(ax, [xc, xc], [y_eje, y_top - 5.5], NARANJA, 1.2)
    ax.text((xc + x1) / 2, y_filas[2], "corte:\n31-12-2015", ha="center", va="center", fontsize=7, color=NARANJA,
            fontweight="bold", linespacing=1.1)
    # hueco sin registro
    xa, xb = x_de(REL_A.stop), x_de(REL_B.start)
    ax.add_patch(Rectangle((xa, y_eje), xb - xa, y_top - 5.5 - y_eje, fc="none", ec="#c6ccd8", lw=0, hatch="////",
                           zorder=0))
    ax.text((xa + xb) / 2, y_top - 6.5, "sin\nregistro", ha="center", va="top", fontsize=7, color=GRIS_OSC,
            style="italic", linespacing=1.05, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
    barras = [("Relación A", REL_A, "Comercio minorista"), ("Relación B", REL_B, "Transporte automotor"),
              ("Relación C", REL_C, "Limpieza de edificios")]
    for (nombre, rel, desc), y in zip(barras, y_filas):
        ax.text(0.5, y + 1.6, nombre, ha="left", va="center", fontsize=7.5, color=GRIS_OSC, fontweight="bold")
        ax.text(0.5, y - 1.8, desc, ha="left", va="center", fontsize=7, color=GRIS_OSC)
        xr0, xr1 = x_de(rel.start), x_de(rel.stop)
        caja(ax, xr0, y - 2, xr1 - xr0, 4, AZUL_CLARO, ec=AZUL, lw=0.8, r=0.8, z=2)
    # el evento de junio de 2005, que se abre en el paso 2
    xe = x_de(EVENTO_A + 0.5)
    ax.plot([xe, xe], [y_filas[0] - 2, y_filas[0] + 2], color=NARANJA, lw=2, zorder=3)
    ax.text(xe, y_filas[0] + 2.4, "jun 2005", ha="center", va="bottom", fontsize=7, color=NARANJA,
            fontweight="bold")
    # eje de años
    ax.plot([x0, x1], [y_eje, y_eje], color=GRIS, lw=0.8)
    for a in range(a0, a1 + 1, 4):
        x = x0 + (a - a0) * (x1 - x0) / (a1 - a0)
        ax.plot([x, x], [y_eje, y_eje - 1], color=GRIS, lw=0.8)
        ax.text(x, y_eje - 1.6, str(a), ha="center", va="top", fontsize=7, color=GRIS_OSC)
    return y_eje - 6


def paso_evento(ax, y_top: float) -> float:
    """Paso 2: la fila de junio de 2005 de la relación A y los seis tokens en que se convierte."""
    paso(ax, y_top, 2, "Cada mes de cada relación es un evento de 6 tokens", "(acá, junio de 2005, relación A)")
    x0 = 22
    anchos = [23] * 6
    campos = ["Salario\n(percentil)", "Tamaño de\nla empresa", "Rama", "Provincia", "Inicio de\nla empresa",
              "fin del\nevento"]
    valores = ["57", "10 a 50", "Comercio\nminorista", "Córdoba", "2001-2005", ""]
    y_cab = y_top - 8.5
    caja(ax, x0, y_cab - 4, sum(anchos[:5]), 8, AZUL, r=0.8)
    y_val = y_cab - 9
    ax.add_patch(Rectangle((x0, y_val - 4), sum(anchos[:5]), 8, fc=AZUL_TABLA, ec=AZUL, lw=0.9, zorder=2))
    for i, (c, v) in enumerate(zip(campos, valores)):
        xc = x0 + sum(anchos[:i]) + anchos[i] / 2
        if i < 5:
            ax.text(xc, y_cab, c, ha="center", va="center", fontsize=7, color="white", fontweight="bold",
                    linespacing=1.05, zorder=4)
            ax.text(xc, y_val, v, ha="center", va="center", fontsize=7.5, color="black", fontweight="bold",
                    linespacing=1.05, zorder=3)
        else:
            ax.text(xc, y_val, c, ha="center", va="center", fontsize=7, color=GRIS_OSC, style="italic",
                    linespacing=1.05)
    y_fich = y_val - 11
    for i in range(6):
        xc = x0 + sum(anchos[:i]) + anchos[i] / 2
        ax.add_patch(FancyArrowPatch((xc, y_val - 4.3), (xc, y_fich + 2.9), arrowstyle="-|>", mutation_scale=7,
                                     color=GRIS, lw=0.8))
    _, filas = eventos_ejemplo()
    assert tokens_de_evento(filas.index((EVENTO_A, "A"))) == TOKENS_EJEMPLO
    fichas(ax, x0, y_fich, TOKENS_EJEMPLO, anchos=anchos)
    ax.text(0.5, y_val, "Fila de\nla MLER", ha="left", va="center", fontsize=7.5, color=GRIS_OSC, fontweight="bold",
            linespacing=1.1)
    ax.text(0.5, y_fich, "Evento", ha="left", va="center", fontsize=7.5, color=GRIS_OSC, fontweight="bold")
    n = len(filas)
    ax.text(x0, y_fich - 5.5, f"El ejemplo tiene {n} eventos ({miles(6 * n)} tokens); con los 4 del fondo, "
            f"{miles(6 * n + N_FONDO)} (paso 4).", ha="left", va="center", fontsize=7.5, color=GRIS_OSC)
    return y_fich - 9.5


def paso_secuencia(ax, y_top: float) -> float:
    """Paso 3: el fondo y algunos eventos de la secuencia, con edad, posición y segmento de cada uno."""
    paso(ax, y_top, 3, "La secuencia de entrada: cada token suma su edad, su posición y su segmento")
    x0 = 22
    # fondo
    y_mes = y_top - 9.5
    y_filas = [y_mes - 8, y_mes - 15, y_mes - 22]
    caja(ax, x0, y_filas[-1] - 3, 17, y_mes + 4 - (y_filas[-1] - 3), "#eef1f6", ec=GRIS, lw=0.8, r=1.0)
    ax.text(x0 + 8.5, y_mes, "fondo", ha="center", va="center", fontsize=7.5, color=GRIS_OSC, fontweight="bold")
    ax.text(x0 + 8.5, (y_filas[0] + y_filas[-1]) / 2, "[CLS]\nSEXO_V\nNAC_1980\n[SEP]", ha="center", va="center",
            fontsize=6.8, color=GRIS_OSC, family="monospace", linespacing=1.3)
    xs = np.linspace(x0 + 27, ANCHO - 8, len(SELECCION))
    for x, m in zip(xs, SELECCION):
        rel = "A" if m in REL_A else "B"
        caja(ax, x - 7.3, y_mes - 3.6, 14.6, 7.2, AZUL_SEL if m in (EVENTO_A,) else AZUL_CLARO, ec=AZUL, lw=0.7,
             r=0.8, z=3)
        ax.text(x, y_mes, f"{etiqueta(m)}\nrelación {rel}", ha="center", va="center", fontsize=6.8, zorder=4,
                linespacing=1.1)
        edad, dias, seg = posiciones(m)
        for y, v in zip(y_filas, (str(edad), miles(dias), str(seg))):
            caja(ax, x - 5.5, y - 2.6, 11, 5.2, "white", ec=GRIS, texto=v, color="black", tam=7.5, negrita=False,
                 lw=0.8, r=0.8, z=4)
    for a, b in pairwise(xs):
        ax.text((a + b) / 2, y_mes, "…", ha="center", va="center", fontsize=8, color=GRIS_OSC)
    for y, txt in zip([y_mes] + y_filas, ["Evento", "Edad (años)", "Posición (días\ndesde 1996)", "Segmento"]):
        ax.text(0.5, y, txt, ha="left", va="center", fontsize=7.5, color=GRIS_OSC, fontweight="bold",
                linespacing=1.05)
    return y_filas[-1] - 8


COLOR_SEGMENTO = {1: "#f1efe6", 2: "#e4eefb", 3: "#e3f3ea"}


def paso_documento(ax, y_top: float) -> float:
    """Paso 4: el documento tal como lo recibe el modelo, en extracto (inicio, un mes con dos relaciones, final)."""
    doc, textos, filas = documento_ejemplo()
    paso(ax, y_top, 4, f"El documento completo: {miles(len(doc))} tokens", "(un extracto; entero en el anexo)")
    k_c = filas.index((mes_idx(2014, 5), "C"))
    ultimo = len(filas) - 1
    # renglones: dos grupos de fichas, o una línea fina con los eventos que se saltean
    renglones = [[("fondo", None), ("ev", 0)], ("puntos", k_c - 1 - 1), [("ev", k_c - 1), ("ev", k_c)],
                 ("puntos", ultimo - k_c - 1), [("ev", ultimo), ("fin", None)]]
    tam, mm_letra, sep = 6.6, 6.6 * 0.6 * 25.4 / 72, 0.8
    y = y_top - 10
    for renglon in renglones:
        if renglon[0] == "puntos":
            ax.text(ANCHO / 2, y + 4.6, f"… {renglon[1]} eventos más …", ha="center", va="center", fontsize=7,
                    color=GRIS_OSC, style="italic")
            y -= 5
            continue
        x = 0.5
        for tipo, k in renglon:
            if tipo == "fin":
                ax.text(x + 2, y, "fin del documento", ha="left", va="center", fontsize=7, color=GRIS_OSC,
                        style="italic")
                continue
            toks = textos[:N_FONDO] if tipo == "fondo" else tokens_de_evento(k)
            anchos = [len(t) * mm_letra + 1.8 for t in toks]
            w = sum(anchos) + sep * (len(toks) - 1) + 2
            seg = 1 if tipo == "fondo" else int(doc.segmento[N_FONDO + 6 * k])
            caja(ax, x, y - 3.6, w, 7.2, COLOR_SEGMENTO[seg], ec="none", r=1.0, z=1)
            rotulo = "fondo · seg. 1" if tipo == "fondo" else \
                f"{etiqueta(filas[k][0])} · rel. {filas[k][1]} · seg. {seg}"
            ax.text(x + 1, y + 4.4, rotulo, ha="left", va="center", fontsize=6.5, color=GRIS_OSC)
            xx = x + 1
            for t, a in zip(toks, anchos):
                especial = t in ("[CLS]", "[SEP]")
                caja(ax, xx, y - 2.4, a, 4.8, "white", ec=GRIS if especial else AZUL, lw=0.6, r=0.7, z=3)
                ax.text(xx + a / 2, y, t, ha="center", va="center", fontsize=tam, family="monospace", zorder=4,
                        color=GRIS_OSC if especial else AZUL)
                xx += a + sep
            x += w + 3
        y -= 11.5
    y += 11.5
    ax.text(0.5, y - 7, "Cada evento lleva su edad, su posición y su segmento (el color del fondo); el fondo va con "
            "posición 0, edad 0 y segmento 1.", ha="left", va="center", fontsize=7, color=GRIS_OSC)
    return y - 11


def paso_modelo(ax, y_top: float) -> float:
    """Paso 5: el transformer resume la secuencia en un vector por persona, del que salen las tareas."""
    paso(ax, y_top, 5, "Del transformer a la representación de la persona y las tareas")
    yc = y_top - 19
    caja(ax, 0.5, yc - 7, 26, 14, "#eef1f6", ec=GRIS, lw=0.8, r=1.0, texto=f"Documento\n({miles(len(documento_ejemplo()[0]))} tokens)",
         color="black", tam=7.5, negrita=False)
    ax.add_patch(FancyArrowPatch((27, yc), (32, yc), arrowstyle="-|>", mutation_scale=8, color=GRIS_OSC, lw=1))
    caja(ax, 32.5, yc - 7, 30, 14, MODELO, texto="Transformer\n(encoder)", tam=8.5)
    ax.text(47.5, yc - 8.5, "pre-entrenado con\nMLM + SOP", ha="center", va="top", fontsize=7, color=GRIS_OSC,
            linespacing=1.1)
    ax.add_patch(FancyArrowPatch((63, yc), (68, yc), arrowstyle="-|>", mutation_scale=8, color=GRIS_OSC, lw=1))
    for i in range(8):
        ax.add_patch(Rectangle((68.5 + i * 2.6, yc - 1.8), 2.4, 3.6, fc=NARANJA, ec="white", lw=0.6, alpha=0.55 +
                               0.05 * (i % 4), zorder=3))
    ax.text(79, yc + 3.2, "un vector\npor persona", ha="center", va="bottom", fontsize=7, color=GRIS_OSC,
            linespacing=1.1)
    tareas = [("T1", "¿Ningún mes registrado en 2019?"), ("T2", "Quintil salarial en 2019"),
              ("T3", "¿Cambia de rama entre 2015 y 2019?"), ("T4", "Tamaño de empresa 2019 vs. 2015")]
    alto_t, gap = 6.2, 1.6
    y_t = [yc + 1.5 * (alto_t + gap) - i * (alto_t + gap) for i in range(4)]
    for (cod, txt), y in zip(tareas, y_t):
        ax.add_patch(FancyArrowPatch((90, yc), (99.5, y), arrowstyle="-|>", mutation_scale=7, color=GRIS, lw=0.8,
                                     connectionstyle="arc3,rad=0"))
        caja(ax, 100, y - alto_t / 2, ANCHO - 100.5, alto_t, "white", ec=NARANJA if cod == "T1" else GRIS,
             lw=1.1 if cod == "T1" else 0.8, r=0.8)
        ax.text(101.8, y, cod, ha="left", va="center", fontsize=7.5, fontweight="bold",
                color=NARANJA if cod == "T1" else "black")
        ax.text(107.5, y, txt, ha="left", va="center", fontsize=7.5, color="black")
    ax.text(ANCHO - 0.5, y_t[-1] - alto_t / 2 - 1.5, "un decodificador por tarea (ajuste fino); T1 es la principal",
            ha="right", va="top", fontsize=7, color=GRIS_OSC, style="italic")
    return y_t[-1] - alto_t / 2 - 6


def dibujar_flujo() -> plt.Figure:
    alto = 228
    fig, ax = lienzo(alto)
    y = paso_trayectoria(ax, alto - 3.5)
    separador(ax, y + 2)
    y = paso_evento(ax, y - 2.5)
    separador(ax, y + 2)
    y = paso_secuencia(ax, y - 2.5)
    separador(ax, y + 2)
    y = paso_documento(ax, y - 2.5)
    separador(ax, y + 2)
    y = paso_modelo(ax, y - 2.5)
    ax.text(0.5, 2, "Valores inventados. Tokens, edad, posición (días desde 1996-01-01) y segmento salen del código "
            "del modelo.", fontsize=6.8, color=GRIS_OSC, style="italic", va="bottom")
    print(f"  [flujo] sobra abajo: {y - 5:.1f} mm")
    controlar(fig, ax, "flujo")
    return fig


def anexo_markdown() -> str:
    """El documento entero del ejemplo: una fila para el fondo y una por evento."""
    doc, textos, filas = documento_ejemplo()
    lineas = ["| # | Mes | Relación | Tokens | Edad | Posición (días) | Segmento |", "|---|---|---|---|---|---|---|",
              f"| — | — | fondo | `{' '.join(textos[:N_FONDO])}` | 0 | 0 | 1 |"]
    for k, (m, rel) in enumerate(filas):
        i = N_FONDO + 6 * k
        lineas.append(f"| {k + 1} | {etiqueta(m)} | {rel} | `{' '.join(tokens_de_evento(k))}` | {doc.edad[i]} | "
                      f"{miles(int(doc.abspos[i]))} | {doc.segmento[i]} |")
    return "\n".join(lineas)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--salida", default=str(INFORMES / "figuras"))
    ap.add_argument("--anexo", action="store_true", help="imprimir el documento del ejemplo como tabla y salir")
    args = ap.parse_args(argv)
    if args.anexo:
        print(anexo_markdown())
        return
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    fig = dibujar_flujo()
    for ext in ("png", "pdf"):  # sin recortar: el ancho queda en 16 cm justos
        fig.savefig(salida / f"esquema_labor2vec_flujo.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  {salida}/esquema_labor2vec_flujo.png y .pdf")


if __name__ == "__main__":
    main()
