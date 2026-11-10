# T2C: v0, v1 y v1.1

Test n = 15,250. Métrica principal: AUC MACRO. Media de semillas con IC del 95 % por bootstrap estratificado; rango = mínimo y máximo entre semillas. `*` = el IC de la diferencia excluye el cero.

| Modelo | Semillas | AUC MACRO | Rango entre semillas |
|---|---|---|---|
| Transformer v0 | 3 | 0.741 [0.736, 0.747] | 0.740-0.743 |
| Transformer v1 | 3 | 0.743 [0.737, 0.748] | 0.741-0.745 |
| Transformer v1.1 | 3 | 0.749 [0.744, 0.754] | 0.748-0.750 |
| GRU v0 | 1 | 0.707 [0.701, 0.713] | — |
| GRU con huecos | 1 | 0.709 [0.703, 0.715] | — |
| Sin pre-entrenar v0 | 1 | 0.562 [0.554, 0.569] | — |
| Sin pre-entrenar con huecos | 1 | 0.564 [0.557, 0.571] | — |
| FFNN | 3 | 0.647 [0.641, 0.654] | 0.645-0.648 |
| Logística | 1 | 0.664 [0.657, 0.671] | — |
| Logística con estado | 1 | 0.641 [0.637, 0.646] | — |
| Tabla de vida | 1 | 0.552 [0.545, 0.560] | — |
| FFNN con tiempo | 3 | 0.629 [0.622, 0.636] | 0.625-0.631 |
| Logística con tiempo (mejor tabular) | 1 | 0.677 [0.670, 0.684] | — |
| Logística con estado y tiempo | 1 | 0.661 [0.656, 0.666] | — |

## Diferencias pareadas (B − A)

| Comparación | AUC MACRO | n |
|---|---|---|
| Transformer v1.1 − v0 | +0.008 [+0.005, +0.010] * | 15,250 |
| Transformer v1 − v0 | +0.001 [-0.001, +0.004] | 15,250 |
| Transformer v1.1 − v1 | +0.007 [+0.004, +0.009] * | 15,250 |
| GRU con huecos − GRU v0 | +0.002 [-0.000, +0.005] | 15,250 |
| Sin pre-entrenar con huecos − v0 | +0.003 [-0.001, +0.007] | 15,250 |
| Pre-entrenamiento v0 (transformer − sin pre-entrenar) | +0.180 [+0.171, +0.188] * | 15,250 |
| Pre-entrenamiento v1 (transformer − sin pre-entrenar con huecos) | +0.178 [+0.170, +0.187] * | 15,250 |
| Pre-entrenamiento v1.1 (transformer − sin pre-entrenar con huecos) | +0.185 [+0.177, +0.193] * | 15,250 |
| Transformer v0 − mejor tabular | +0.065 [+0.059, +0.071] * | 15,250 |
| Transformer v1 − mejor tabular | +0.066 [+0.060, +0.072] * | 15,250 |
| Transformer v1.1 − mejor tabular | +0.073 [+0.067, +0.078] * | 15,250 |

## Por fracción de meses sin registro de la persona

| Comparación | ninguno | hasta 10 % | 10-30 % | 30-50 % | 50-70 % | 70-100 % |
|---|---|---|---|---|---|---|
| n | 5,385 | 3,588 | 3,297 | 1,832 | 899 | 249 |
| Transformer v1.1 − v0 | +0.008 [+0.004, +0.013] * | +0.006 [+0.001, +0.011] * | +0.008 [+0.002, +0.014] * | +0.008 [+0.000, +0.016] * | +0.005 [-0.005, +0.016] | +0.003 [-0.019, +0.022] |
| Transformer v1 − v0 | +0.002 [-0.003, +0.007] | -0.002 [-0.008, +0.003] | +0.000 [-0.006, +0.006] | +0.004 [-0.003, +0.011] | +0.004 [-0.007, +0.015] | -0.008 [-0.030, +0.013] |
| Transformer v1.1 − v1 | +0.006 [+0.002, +0.010] * | +0.008 [+0.004, +0.013] * | +0.008 [+0.003, +0.013] * | +0.004 [-0.002, +0.011] | +0.001 [-0.008, +0.010] | +0.011 [-0.009, +0.031] |
| GRU con huecos − GRU v0 | +0.002 [-0.001, +0.006] | +0.004 [-0.000, +0.010] | +0.002 [-0.004, +0.007] | +0.003 [-0.004, +0.009] | +0.000 [-0.009, +0.010] | -0.003 [-0.020, +0.013] |
