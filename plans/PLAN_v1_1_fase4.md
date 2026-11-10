# Plan de la fase 4 de v1.1: ajuste fino en las tareas reales, con v0, v1 y v1.1

Escrito el 2026-11-09. **Aprobado por el usuario el 2026-11-09, con alcance A + B + C y la consigna de poder comparar v0, v1 y v1.1.** No se encoló nada todavía. Antecedentes: `plans/PLAN_v1.md` (fase 4) y `v1_1/informes/fase3.md`.

## 1. Qué se quiere responder

1. **La pregunta original de v1:** ¿ver los meses sin registro mejora la predicción de las trayectorias? Se responde con **v1.1 contra v0** y con **v1 contra v0**.
2. **¿Importan los arreglos del pre-entrenamiento?** Se responde con **v1.1 contra v1**. Las dos leen las mismas historias y se ajustan igual; sólo difiere cómo se pre-entrenó el modelo. Los tres arreglos (SOP sin atajo, `SINREG` sólo como entrada, cantidad tapada como en v0) entraron juntos, así que se mide su efecto en conjunto.
3. **¿La codificación ayuda sin pre-entrenamiento?** Se responde con el GRU y el transformer sin pre-entrenar, con huecos contra sin huecos (v0). Estos modelos no usan pre-entrenamiento, así que sirven igual para v1 y v1.1.
4. **¿Cuánto aporta el pre-entrenamiento con huecos?** Transformer pre-entrenado contra sin pre-entrenar, dentro de las historias con huecos y comparado con lo mismo en v0.

Las tareas, los ajustes y las personas de test son los mismos que en v0:

| Tarea | Qué predice | Métrica principal | v0, transformer (3 semillas) | Mejor línea de base de v0 |
|---|---|---|---|---|
| T1 | Salida del empleo registrado (2019) | AUL | 0,619 | logística con tiempo 0,634 |
| T2 | Quintil salarial de 2019 | QWK | 0,830 | GRU 0,828 |
| T3 | Cambio de rama (letra) | AUL | 0,725 | logística con tiempo 0,731 |
| T4 | Cambio de tamaño de empresa | AUC macro | 0,772 | GRU 0,746 |
| T2c | Baja, igual o sube de quintil | AUC macro | 0,741 | GRU 0,707 |
| T3d | A qué letra va quien cambia | AUC macro | 0,659 | logística con estado 0,661 |
| T4c | Cambia de tamaño, sí o no | AUL | 0,702 | GRU 0,682 |

### Criterios, fijados antes de correr

- **Criterio de éxito de v1** (de `PLAN_v1.md`): T1 mejora respecto de v0 y alcanza a la logística con tiempo (0,634), sin que T2-T4 empeoren. Se evalúa por separado para v1.1 y para v1. Si no se cumple, se documenta como resultado negativo.
- **«Mejora» o «empeora»:** el intervalo del 95 % de la diferencia pareada (mismas personas de test, media de 3 semillas, bootstrap estratificado por clase, 1.000 remuestreos) queda entero por encima o por debajo de cero. Si incluye el cero, es **empate**.
- **«Alcanza 0,634»:** la AUL media en T1 no queda significativamente por debajo de la logística con tiempo (misma prueba pareada).
- **Ruido de semilla:** el intervalo pareado refleja la variación entre personas, no la que viene de re-entrenar. Junto a cada diferencia se informa el rango entre las 3 semillas de cada versión. Una diferencia menor que ese rango se lee como empate aunque el intervalo excluya el cero.

### Predicción escrita antes de correr (v1.1 contra v1)

En el diagnóstico (`v1_1/informes/fase3.md`), v1.1 completa el empleo peor que v1 en personas con pocos huecos (+0,064 nats sin huecos) y mejor en personas con muchos (−0,039 con 70-100 % de meses sin registro). **Si eso se traslada a las tareas, la diferencia v1.1 − v1 debería ser negativa en los grupos con pocos huecos y cero o positiva en los de muchos.** Se calcula por grupos de fracción de meses sin registro, con los mismos cortes del diagnóstico: ninguno, hasta 10 %, 10-30 %, 30-50 %, 50-70 % y 70-100 %. Se informa también para v1.1 − v0 y v1 − v0. Los grupos chicos van a tener intervalos anchos: se informa el tamaño de cada uno.

## 2. Qué se corre

Mismas configuraciones que v0 (`v1_1/configs/ajuste_*.yaml` y `gru_*.yaml`, con `grilla: true`). Nombres de corrida iguales a los de v0, en carpetas separadas por versión:

| Carpeta en `~/labor2vec/v1_1/runs/` | Qué contiene | Modelo de partida |
|---|---|---|
| `<corrida>` | Transformer v1.1, GRU y transformer sin pre-entrenar | `~/labor2vec/v1_1/runs/pre_150ep/modelo_final.pt` |
| `v1pre/<corrida>` | Transformer v1 | `~/labor2vec/v1/runs/pre_150ep/modelo_final.pt` (con `--set preentrenado=...`) |

El transformer de v1 se ajusta con el código de `v1_1/`. Las opciones nuevas de v1.1 sólo actúan en el pre-entrenamiento (MLM y SOP), así que el ajuste fino es idéntico al que haría el código de `v1/`.

| Bloque | Qué | Semillas | Corridas |
|---|---|---|---|
| **A** | Transformer v1.1 en T1, T2, T3, T4 | 0, 1, 2 | 12 |
| **A** | Transformer v1 en T1, T2, T3, T4 | 0, 1, 2 | 12 |
| **A** | GRU con huecos en T1, T2, T3, T4 | 0, 1, 2 | 12 |
| **B** | Transformer v1.1 en T2c, T3d, T4c | 0, 1, 2 | 9 |
| **B** | Transformer v1 en T2c, T3d, T4c | 0, 1, 2 | 9 |
| **B** | GRU con huecos en T2c, T3d, T4c | 0 | 3 |
| **C** | Transformer sin pre-entrenar con huecos, en las 7 tareas | 0 | 7 |
| | **Total** | | **64** |

Las semillas coinciden con las de v0: 3 semillas en T1 a T4 y en las variantes del transformer, y 1 semilla en el GRU de las variantes y en el transformer sin pre-entrenar. Así cada comparación tiene la misma cantidad de semillas de los dos lados.

- **T1 usa lr 0,001**, como en v0 (`t1_l2v_lr0001`, elegida por validación en la fase 6). El YAML de T1 de `v1_1` trae 0,01 por herencia: se corrige en el archivo. Las demás tareas ya usan 0,001.
- **Las líneas de base tabulares no se vuelven a correr:** no dependen de cómo se escribe la historia. Se usan las predicciones de v0 (`v0/runs/t*_tab`, `t*_tabt`).
- **Fuera de esta fase:** los controles de la fase 8 (sin atributos de último valor, tiempo destruido), el control `sinreg: uno` (fase 5 de `PLAN_v1.md`) y el análisis del espacio de personas. Se deciden después, con los resultados.

## 3. Cambios de código y verificación local

1. `v1_1/configs/ajuste_t1.yaml`: lr 0,01 → 0,001.
2. **Test nuevo**: ajuste fino de punta a punta con `grilla: true` y un pre-entrenado con el vocabulario con `SINREG`, para el transformer pre-entrenado, el transformer sin pre-entrenar y el GRU. Hoy no hay ninguno, porque v1 nunca llegó a esta fase. Comprueba que las predicciones salgan para todas las personas y que los documentos del ajuste fino tengan `SINREG`.
3. **Script de comparación** `v1_1/scripts/comparar_versiones.py`. Para cada tarea:
   - Lee las predicciones de test de `v0/runs`, `v1_1/runs` y `v1_1/runs/v1pre`, y verifica que sean las mismas personas.
   - Calcula la métrica principal y las secundarias de cada modelo (media de semillas, con IC y rango entre semillas).
   - Calcula las diferencias pareadas, con IC, de todas las comparaciones de la sección 1: transformer v1.1 − v0, v1 − v0 y v1.1 − v1; GRU con huecos − GRU v0; sin pre-entrenar con huecos − sin pre-entrenar v0; cada transformer contra la mejor línea de base.
   - Calcula las mismas diferencias por grupos de fracción de meses sin registro, que se mide sobre la historia de cada persona de test hasta el corte.
   - Escribe tablas en markdown y un JSON.
   Reusa `tareas/metricas.py` (`bootstrap_diferencia`, `multiclase`, `aul`).
4. Suite de tests completa.

## 4. Pasos

| Paso | Qué | Dónde | Costo | Necesita OK |
|---|---|---|---|---|
| 1 | Cambios y tests de la sección 3 | local | ~1-2 h | aprobado |
| 2 | Sincronizar el código en `~/labor2vec/v1_1` (`sincronizar_mendieta.sh subir`) y crear `runs/v1pre` | Mendieta | minutos | aprobado |
| 3 | **Prueba con tres corridas reales:** `t1_l2v_lr0001` (v1.1), `t1_gru_s0` y `t1_scratch_s0` | Mendieta, `short` | 3 jobs de ≤ 1 h | sí, antes de encolar |
| 4 | Con el tiempo medido en el paso 3, encolar las otras 61 corridas. Una corrida que no entre en 55 min necesita un segundo tramo con el mismo comando (`ajustar.sbatch` se reanuda solo) | Mendieta, `short` | 61 jobs más los segundos tramos | sí, antes de encolar |
| 5 | Bajar predicciones y métricas (sin checkpoints) y comprobar que cada carpeta tenga `predicciones_test.parquet`. Las que falten se reencolan con OK: un job puede terminar COMPLETED sin haber terminado | local | minutos | — |
| 6 | `comparar_versiones.py` e informe `v1_1/informes/fase4.md` | local | ~10-20 min de CPU | — |

**Por qué la prueba del paso 3.** Las historias con huecos tienen en promedio 1,4 veces más tokens que en v0. En v0 el transformer procesaba ~180 secuencias por segundo y el GRU ~128. Estimo que el transformer de T1 tarda 30-45 min, el GRU 45-70 min y el sin pre-entrenar probablemente más, porque suele usar todas las épocas. Las tareas que en v0 llegaron a 25 épocas (T3, T2c) pueden pasar los 55 min. Medirlo antes evita encolar 61 jobs a ciegas. Las tres corridas de prueba no se repiten: son parte de los resultados, una de cada tipo.

**Costo total estimado:** 64 corridas de 30-70 min, unas 45-60 h de GPU en la cola `short`, más los segundos tramos. Calendario según la cola: dos a cuatro días. Se encola por tandas de ~20 jobs, como en v0, empezando por el bloque A.

**Mails:** la regla es BEGIN, END y FAIL en cada `sbatch`, que da ~190 mails más los de los segundos tramos. Pendiente de confirmar con el usuario si, sólo para esta tanda, prefiere END y FAIL (~130).
