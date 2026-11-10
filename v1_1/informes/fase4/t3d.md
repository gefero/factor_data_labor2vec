# T3D: v0, v1 y v1.1

Test n = 1,683. Métrica principal: AUC MACRO. Media de semillas con IC del 95 % por bootstrap estratificado; rango = mínimo y máximo entre semillas. `*` = el IC de la diferencia excluye el cero.

| Modelo | Semillas | AUC MACRO | Rango entre semillas |
|---|---|---|---|
| Transformer v0 | 3 | 0.659 [0.644, 0.674] | 0.647-0.668 |
| Transformer v1 | 3 | 0.668 [0.653, 0.683] | 0.664-0.673 |
| Transformer v1.1 | 3 | 0.672 [0.657, 0.686] | 0.669-0.676 |
| GRU v0 | 1 | 0.652 [0.636, 0.667] | — |
| GRU con huecos | 1 | 0.657 [0.641, 0.672] | — |
| Sin pre-entrenar v0 | 1 | 0.574 [0.558, 0.591] | — |
| Sin pre-entrenar con huecos | 1 | 0.572 [0.554, 0.588] | — |
| FFNN | 3 | 0.632 [0.616, 0.647] | 0.630-0.635 |
| Logística | 1 | 0.617 [0.600, 0.633] | — |
| Logística con estado | 1 | 0.661 [0.646, 0.674] | — |
| Tabla de vida | 1 | 0.551 [0.534, 0.567] | — |
| FFNN con tiempo | 3 | 0.581 [0.567, 0.597] | 0.578-0.587 |
| Logística con tiempo | 1 | 0.619 [0.602, 0.635] | — |
| Logística con estado y tiempo (mejor tabular) | 1 | 0.667 [0.652, 0.682] | — |

## Diferencias pareadas (B − A)

| Comparación | AUC MACRO | n |
|---|---|---|
| Transformer v1.1 − v0 | +0.013 [+0.002, +0.023] * | 1,683 |
| Transformer v1 − v0 | +0.009 [-0.002, +0.019] | 1,683 |
| Transformer v1.1 − v1 | +0.004 [-0.006, +0.013] | 1,683 |
| GRU con huecos − GRU v0 | +0.005 [-0.002, +0.012] | 1,683 |
| Sin pre-entrenar con huecos − v0 | -0.003 [-0.016, +0.011] | 1,683 |
| Pre-entrenamiento v0 (transformer − sin pre-entrenar) | +0.085 [+0.066, +0.104] * | 1,683 |
| Pre-entrenamiento v1 (transformer − sin pre-entrenar con huecos) | +0.097 [+0.079, +0.115] * | 1,683 |
| Pre-entrenamiento v1.1 (transformer − sin pre-entrenar con huecos) | +0.100 [+0.082, +0.117] * | 1,683 |
| Transformer v0 − mejor tabular | -0.008 [-0.025, +0.009] | 1,683 |
| Transformer v1 − mejor tabular | +0.001 [-0.016, +0.018] | 1,683 |
| Transformer v1.1 − mejor tabular | +0.005 [-0.011, +0.020] | 1,683 |

## Por fracción de meses sin registro de la persona

| Comparación | ninguno | hasta 10 % | 10-30 % | 30-50 % | 50-70 % | 70-100 % |
|---|---|---|---|---|---|---|
| n | 427 | 339 | 456 | 269 | 148 | 44 |
| Transformer v1.1 − v0 | +0.017 [-0.003, +0.036] | -0.001 [-0.024, +0.022] | +0.013 [-0.009, +0.034] | +0.027 [+0.002, +0.053] * | +0.042 [-0.001, +0.085] | -0.043 [-0.115, +0.028] |
| Transformer v1 − v0 | +0.016 [-0.005, +0.035] | +0.007 [-0.018, +0.032] | +0.007 [-0.014, +0.028] | +0.015 [-0.012, +0.042] | +0.033 [-0.009, +0.074] | -0.030 [-0.101, +0.044] |
| Transformer v1.1 − v1 | +0.001 [-0.017, +0.019] | -0.008 [-0.029, +0.013] | +0.005 [-0.014, +0.023] | +0.012 [-0.010, +0.034] | +0.009 [-0.023, +0.040] | -0.013 [-0.094, +0.069] |
| GRU con huecos − GRU v0 | +0.010 [-0.004, +0.025] | +0.011 [-0.006, +0.027] | -0.001 [-0.015, +0.014] | -0.000 [-0.021, +0.020] | +0.007 [-0.018, +0.031] | -0.006 [-0.043, +0.028] |
