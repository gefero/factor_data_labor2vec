# Plan de la fase 4b: cuánto mueve las tareas el azar del pre-entrenamiento

Escrito el 2026-11-10. **Sin aprobar. No se encoló nada.** Antecedente: `v1_1/informes/fase4.md`, sección 11, opción 1.

## 1. Qué se quiere responder

En la fase 4, v1 supera a v0 en T1 por +0,010 de AUL, y hay diferencias firmes en T4 (v1) y T2c (v1.1). Pero de cada versión hay **un solo pre-entrenamiento**: las 3 semillas de cada una son del ajuste fino y parten del mismo modelo. No sabemos cuánto cambiaría el resultado con otro pre-entrenamiento de la misma versión.

De v0 existen otros dos pre-entrenados, con semillas 1 y 2 (`~/labor2vec/v0/runs/pre_150ep_s1` y `_s2`, verificados en Mendieta el 2026-11-10). Nunca se ajustaron en las tareas. Ajustarlos da tres pre-entrenamientos de v0 y permite medir ese azar sin pre-entrenar nada.

**Pregunta:** ¿la diferencia entre versiones es mayor que la diferencia entre dos pre-entrenamientos de v0?

## 2. Qué se corre

Mismo ajuste fino que en la fase 6 de v0 y la fase 4: mismas configuraciones (`v0/configs/ajuste_*.yaml`, T1 con lr 0,001), semillas de ajuste 0, 1 y 2, código de `v0/`. Sólo cambia el modelo de partida (`--set preentrenado=...`).

| Alcance | Tareas | Corridas | GPU estimada |
|---|---|---|---|
| **Mínimo** | T1 | 2 pre-entrenados × 3 semillas = 6 | ~3 h |
| **Recomendado** | T1, T3, T4, T2c | 24 | ~11 h |

Las cuatro tareas del alcance recomendado son las que tienen diferencias firmes o probables en la fase 4. T2, T3d y T4c dieron empate y no se incluyen.

Carpetas: `~/labor2vec/v0/runs/pre_s1/<corrida>` y `pre_s2/<corrida>`, con los mismos nombres de corrida que v0. No se toca ninguna corrida existente.

## 3. Criterio, fijado antes de correr

Para cada tarea hay tres valores de v0, uno por pre-entrenamiento (cada uno, media de 3 semillas de ajuste), en test y en validación.

- **La diferencia de la versión supera el azar del pre-entrenamiento** si la versión con huecos queda por encima de los **tres** valores de v0, en test y en validación.
- **No lo supera** si alguno de los otros dos pre-entrenados de v0 iguala o pasa a la versión con huecos en alguna de las dos muestras.
- Se informa además el rango entre los tres pre-entrenados de v0 y la diferencia pareada de la versión con huecos contra cada uno, con IC.

Límite que queda aun si el resultado es favorable: de v1 y v1.1 sigue habiendo un solo pre-entrenamiento. Tres valores de v0 dan una idea del tamaño del azar, no una distribución.

## 4. Pasos

| Paso | Qué | Dónde | Necesita OK |
|---|---|---|---|
| 1 | Script de encolado (`v0/scripts/cluster/fase4b_encolar.sh`, con `--listar`) y extender `fase4_detalle.py` para leer `pre_s1` y `pre_s2` | local | con la aprobación de este plan |
| 2 | Sincronizar el script a `~/labor2vec/v0` | Mendieta | con la aprobación de este plan |
| 3 | Encolar, con mail BEGIN, END y FAIL en cada job | Mendieta, `short` | sí, antes de encolar |
| 4 | Bajar predicciones (sin checkpoints); reencolar las que falten sólo con autorización | local | — |
| 5 | Comparación y sección nueva en `v1_1/informes/fase4.md` | local, ~5 min de CPU | — |
