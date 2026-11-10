"""Fase 4 de v1.1 (plans/PLAN_v1_1_fase4.md): configuraciones, ajuste fino con la grilla y comparación de versiones."""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from labor2vec import ajustar
from labor2vec.entrenar import cargar_config
from labor2vec.modelo.config import HPARAMS_MINIMO, hparams
from labor2vec.modelo.pretrain import TransformerEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comparar_versiones as cv

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
VENTANA = 30  # el panel sintético llega hasta el mes ~40: con este corte hay huecos de los dos tipos


@pytest.mark.parametrize("ruta", sorted(CONFIGS.glob("ajuste_*.yaml")) + sorted(CONFIGS.glob("gru_*.yaml")),
                         ids=lambda p: p.stem)
def test_configs_de_ajuste_usan_la_grilla_el_modelo_de_v1_1_y_lr_0001(ruta):
    cfg = yaml.safe_load(ruta.read_text())
    assert cfg["datos"]["grilla"] is True
    assert cfg["preentrenado"] == "~/labor2vec/v1_1/runs/pre_150ep/modelo_final.pt"
    assert cfg["ajuste"]["lr"] == pytest.approx(0.001)  # T1 incluida: la elegida por validación en v0


@pytest.fixture(scope="module")
def t1(mundo, tmp_path_factory):
    ids = np.arange(1, 61)
    ruta = tmp_path_factory.mktemp("t1") / "t1.parquet"
    pq.write_table(pa.table({"id_trabajador": ids, "edad_corte": 30 + ids % 20, "y_2019": ids % 3 == 0,
                             "y_2021": ids % 2 == 0}), ruta)
    return ruta


@pytest.fixture(scope="module")
def pre(mundo, tmp_path_factory):
    """Pre-entrenado chico con el vocabulario completo (incluye los dos `SINREG`, como el de v1 y v1.1)."""
    hp = hparams(HPARAMS_MINIMO, vocab_size=len(mundo["vocab"]), max_length=256, n_tokens_fondo=4)
    torch.manual_seed(0)
    m = TransformerEncoder(hp)
    ruta = tmp_path_factory.mktemp("pre") / "modelo_final.pt"
    torch.save({"state_dict": m.state_dict(), "hparams": dict(m.hparams)}, ruta)
    return ruta


def _cfg(config, mundo, t1, pre, tmp_path, cambios=()):
    cfg = cargar_config(str(CONFIGS / config), [
        f"datos.corpus={mundo['salida']}", f"datos.t1={t1}", "datos.tamano_lote=4", "datos.max_length=256",
        "datos.num_workers=0", f"datos.fin_ventana={VENTANA}", f"preentrenado={pre}", "entrenamiento.precision=32-true",
        "entrenamiento.acumular=1", "entrenamiento.pasos_por_epoca=3", "entrenamiento.epocas_min=1",
        "entrenamiento.epocas_max=2", "entrenamiento.guardar_cada_pasos=2", f"entrenamiento.salida={tmp_path / 'run'}",
        *cambios])
    ruta = tmp_path / "cfg.yaml"
    ruta.write_text(yaml.safe_dump(cfg))
    return cfg, ruta


def test_el_ajuste_fino_ve_los_sinreg(mundo, t1, pre, tmp_path):
    cfg, _ = _cfg("ajuste_t1.yaml", mundo, t1, pre, tmp_path)
    dm, modelo = ajustar.preparar(cfg)
    sinreg = mundo["vocab"].tablas()["sinreg"]
    for split in ("train", "val", "test"):
        ds = dm.ds[split]
        con = [np.isin(ds[k]["input_ids"][0], sinreg).any() for k in range(len(ds))]
        assert any(con), split
    assert modelo.encoder.embedding.token.parametrizations.weight.original.shape[0] == len(mundo["vocab"])


@pytest.mark.parametrize("config,cambios", [("ajuste_t1.yaml", ()), ("ajuste_t1.yaml", ("ajuste.desde_cero=true",)),
                                            ("gru_t1.yaml", ())], ids=["transformer", "sin_preentrenar", "gru"])
def test_ajustar_con_grilla_de_punta_a_punta(mundo, t1, pre, tmp_path, config, cambios):
    _, ruta = _cfg(config, mundo, t1, pre, tmp_path, cambios)
    ajustar.main(["--config", str(ruta)])
    run = tmp_path / "run"
    assert (run / "modelo_final.pt").exists()
    ids = set()
    for split in ("val", "test"):
        t = pq.read_table(run / f"predicciones_{split}.parquet").to_pydict()
        assert len(t["p"]) > 0 and all(0.0 <= p <= 1.0 for p in t["p"])
        ids |= set(t["id_trabajador"])
    assert ids <= set(range(1, 61))


# ---- comparar_versiones.py ------------------------------------------------------------------------------------------
def _escribir(carpeta: Path, ids, y, p, etiqueta="y_2019"):
    carpeta.mkdir(parents=True)
    cols = {"p": p} if p.ndim == 1 else {f"p_{k}": p[:, k] for k in range(p.shape[1])}
    pq.write_table(pa.table({"id_trabajador": ids, etiqueta: y, **cols}), carpeta / "predicciones_test.parquet")


def _mundo_predicciones(tmp_path, K=2):
    rng = np.random.default_rng(0)
    n = 4000
    ids = rng.permutation(np.arange(10_000, 10_000 + n))  # desordenados: `leer` los ordena
    y = rng.integers(0, K, n)

    def pred(calidad):
        if K == 2:
            return np.clip(calidad * y + (1 - calidad) * rng.random(n), 0, 1)
        s = calidad * np.eye(K)[y] + (1 - calidad) * rng.random((n, K))
        return s / s.sum(1, keepdims=True)

    t, et = ("t1", "y_2019") if K == 2 else ("t4", "y")
    l2v = "t1_l2v_lr0001" if K == 2 else "t4_l2v_s0"
    v0, v11, v1 = tmp_path / "v0", tmp_path / "v11", tmp_path / "v1"
    _escribir(v0 / l2v, ids, y, pred(0.3), et)
    _escribir(v0 / (l2v + "_s1" if K == 2 else "t4_l2v_s1"), ids, y, pred(0.3), et)
    _escribir(v0 / f"{t}_gru_s0", ids, y, pred(0.2), et)
    _escribir(v0 / f"{t}_tab" / "logistica", ids, y, pred(0.1), et)
    _escribir(v0 / f"{t}_tabt" / "logistica_t", ids, y, pred(0.25), et)
    _escribir(v11 / l2v, ids, y, pred(0.6), et)
    _escribir(v11 / f"{t}_gru_s0", ids, y, pred(0.2), et)
    _escribir(v1 / l2v, ids, y, pred(0.3), et)
    return t, (v0, v11, v1), np.sort(ids), rng


@pytest.mark.parametrize("K", [2, 3])
def test_comparar_versiones_signos_grupos_y_tabla(tmp_path, K):
    t, dirs, ids, rng = _mundo_predicciones(tmp_path, K)
    preds = cv.cargar(t, dirs)
    assert set(preds) == {"Transformer v0", "Transformer v1", "Transformer v1.1", "GRU v0", "GRU con huecos",
                          "Logística", "Logística con tiempo"}
    assert len(preds["Transformer v0"]) == 2
    frac = rng.random(len(ids)) * (rng.random(len(ids)) > 0.2)  # ~20 % sin huecos
    r = cv.comparar(t, preds, frac, n_boot=50)
    c = r["comparaciones"]
    assert r["mejor_tabular"] == "Logística con tiempo"
    assert c["Transformer v1.1 − v0"]["dif"] > 0 and c["Transformer v1.1 − v0"]["ic"][0] > 0
    assert c["Transformer v1.1 − v1"]["dif"] > 0
    assert c["Transformer v0 − mejor tabular"]["dif"] > 0
    assert "Sin pre-entrenar con huecos − v0" not in c  # faltan esas corridas: se omite
    g = r["por_huecos"]["Transformer v1.1 − v0"]
    assert sum(x["n"] for x in g.values()) == len(ids) and g["ninguno"]["n"] > 0
    texto = cv.markdown(r)
    assert "Transformer v1.1 − v1" in texto and "70-100 %" in texto


def test_comparar_versiones_exige_las_mismas_personas(tmp_path):
    t, dirs, ids, _ = _mundo_predicciones(tmp_path)
    _escribir(dirs[2] / "t1_l2v_lr0001_s1", ids[:-1], np.zeros(len(ids) - 1, bool), np.full(len(ids) - 1, 0.5))
    with pytest.raises(AssertionError, match="mismas personas"):
        cv.cargar(t, dirs)
