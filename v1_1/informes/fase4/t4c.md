# T4C: v0, v1 y v1.1

Test n = 15,317. Métrica principal: AUL. Media de semillas con IC del 95 % por bootstrap estratificado; rango = mínimo y máximo entre semillas. `*` = el IC de la diferencia excluye el cero.

| Modelo | Semillas | AUL | Rango entre semillas |
|---|---|---|---|
| Transformer v0 | 3 | 0.702 [0.695, 0.710] | 0.701-0.703 |
| Transformer v1 | 3 | 0.700 [0.693, 0.708] | 0.699-0.701 |
| Transformer v1.1 | 3 | 0.701 [0.693, 0.708] | 0.698-0.704 |
| GRU v0 | 1 | 0.682 [0.675, 0.690] | — |
| GRU con huecos | 1 | 0.683 [0.675, 0.690] | — |
| Sin pre-entrenar v0 | 1 | 0.657 [0.650, 0.665] | — |
| Sin pre-entrenar con huecos | 1 | 0.662 [0.655, 0.671] | — |
| FFNN | 3 | 0.657 [0.650, 0.666] | 0.657-0.658 |
| Logística | 1 | 0.658 [0.650, 0.666] | — |
| Logística con estado | 1 | 0.632 [0.624, 0.641] | — |
| Tabla de vida | 1 | 0.569 [0.560, 0.578] | — |
| FFNN con tiempo | 3 | 0.675 [0.667, 0.684] | 0.674-0.676 |
| Logística con tiempo (mejor tabular) | 1 | 0.688 [0.681, 0.696] | — |
| Logística con estado y tiempo | 1 | 0.680 [0.672, 0.688] | — |

## Diferencias pareadas (B − A)

| Comparación | AUL | n |
|---|---|---|
| Transformer v1.1 − v0 | -0.002 [-0.004, +0.001] | 15,317 |
| Transformer v1 − v0 | -0.002 [-0.005, +0.000] | 15,317 |
| Transformer v1.1 − v1 | +0.000 [-0.002, +0.003] | 15,317 |
| GRU con huecos − GRU v0 | +0.001 [-0.001, +0.003] | 15,317 |
| Sin pre-entrenar con huecos − v0 | +0.005 [+0.001, +0.009] * | 15,317 |
| Pre-entrenamiento v0 (transformer − sin pre-entrenar) | +0.045 [+0.038, +0.052] * | 15,317 |
| Pre-entrenamiento v1 (transformer − sin pre-entrenar con huecos) | +0.038 [+0.032, +0.044] * | 15,317 |
| Pre-entrenamiento v1.1 (transformer − sin pre-entrenar con huecos) | +0.038 [+0.032, +0.044] * | 15,317 |
| Transformer v0 − mejor tabular | +0.014 [+0.009, +0.020] * | 15,317 |
| Transformer v1 − mejor tabular | +0.012 [+0.007, +0.018] * | 15,317 |
| Transformer v1.1 − mejor tabular | +0.013 [+0.007, +0.018] * | 15,317 |

## Por fracción de meses sin registro de la persona

| Comparación | ninguno | hasta 10 % | 10-30 % | 30-50 % | 50-70 % | 70-100 % |
|---|---|---|---|---|---|---|
| n | 5,403 | 3,596 | 3,311 | 1,847 | 909 | 251 |
| Transformer v1.1 − v0 | -0.002 [-0.007, +0.003] | -0.001 [-0.007, +0.004] | -0.002 [-0.008, +0.003] | -0.003 [-0.010, +0.003] | -0.002 [-0.015, +0.010] | -0.005 [-0.026, +0.015] |
| Transformer v1 − v0 | -0.002 [-0.006, +0.003] | -0.001 [-0.006, +0.004] | -0.006 [-0.011, -0.001] * | -0.003 [-0.009, +0.004] | -0.008 [-0.019, +0.004] | +0.007 [-0.012, +0.027] |
| Transformer v1.1 − v1 | -0.000 [-0.005, +0.004] | -0.001 [-0.005, +0.004] | +0.004 [-0.002, +0.008] | -0.001 [-0.007, +0.005] | +0.005 [-0.004, +0.014] | -0.013 [-0.027, +0.002] |
| GRU con huecos − GRU v0 | -0.003 [-0.007, +0.001] | +0.000 [-0.004, +0.005] | +0.003 [-0.002, +0.007] | +0.007 [+0.001, +0.013] * | -0.002 [-0.010, +0.006] | -0.000 [-0.013, +0.014] |
