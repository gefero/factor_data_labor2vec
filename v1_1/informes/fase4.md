# Fase 4: v0, v1 y v1.1 en las tareas

Generado el 2026-11-10 y actualizado el 2026-11-11 con la fase 4b (sección 11), que corrige varias conclusiones de las secciones 4 a 9: donde hay diferencia, las secciones 9 y 11 mandan. Plan: `plans/PLAN_v1_1_fase4.md` (fase 4b: `plans/PLAN_v1_1_fase4b.md`). Antecedentes: `plans/PLAN_v1.md` (criterio de éxito de v1), `v1/informes/fase3.md` y `fase3_evaluacion.md` (pre-entrenamiento de v1), `v1_1/informes/fase3.md` (pre-entrenamiento de v1.1) y los informes de las fases 6, 6b y 8 de v0.

Archivos que acompañan a este informe, en `v1_1/informes/fase4/`:

- `t1.md`, `t2.md`, `t3.md`, `t4.md`, `t2c.md`, `t3d.md`, `t4c.md`: tablas completas por tarea (`scripts/comparar_versiones.py`).
- `detalle.json`: todo lo demás que se cita acá (`scripts/fase4_detalle.py`).
- `corridas.md`: las 107 corridas una por una (las 64 de esta fase y sus 43 pares de v0).
- `fase4b.md` y `fase4b.json`: la comparación con los otros dos pre-entrenados de v0 (`scripts/fase4b_comparar.py`; sección 11). Las 24 corridas nuevas están en `v0/runs/pre_s1/` y `pre_s2/`.

## Resumen

- **Qué dejó la fase 4b (sección 11).** Se ajustaron en T1, T3, T4 y T2c los otros dos pre-entrenados de v0. Resultado: **sólo dos ventajas sobreviven al azar del pre-entrenamiento: la de v1 en T1 y la de v1.1 en T2c.** Las mejoras de v1 en T3 y T4 y la de v1.1 en T4 se explican por que el pre-entrenado de v0 que usé de referencia (semilla 0) quedó 0,004-0,006 por debajo de los otros dos en esas tareas. Lo que sigue en este resumen está escrito con esa corrección.
- **Escribir los meses sin registro no perjudica al transformer y lo ayuda un poco, en dos tareas.** En las 7 tareas, v1 y v1.1 igualan o superan a v0. Las ganancias que resisten son chicas: +0,010 a +0,017 en T1 (v1) y +0,006 a +0,008 en T2c (v1.1).
- **v1 mejora T1, y eso es firme.** La AUL sube de 0,619 a 0,628 (+0,010 [+0,005, +0,014]). La misma diferencia aparece en las personas de validación (+0,010 [+0,006, +0,014]), con la etiqueta de 2021 y en los 9 pares de semillas. **Resiste también al azar del pre-entrenamiento:** contra los otros dos pre-entrenados de v0 la diferencia es +0,012 y +0,017, y los tres v0 quedan en un rango de 0,007, menos que el margen mínimo de v1 (+0,010).
- **Que v1 «alcance» a la logística con variables de tiempo no es firme.** En test queda a −0,006 [−0,013, +0,001], que según la regla del plan cuenta como alcanzarla. En validación queda a −0,009 [−0,016, −0,002], significativamente por debajo. v1 achica la distancia a la mitad, pero no se puede afirmar que la cierre.
- **Criterio de éxito de `PLAN_v1.md`:** v1 lo cumple tal como se fijó (sobre test), por margen estrecho y con la salvedad anterior. v1.1 no lo cumple: en T1 empata con v0.
- **v1.1 es la mejor versión en T2c**, con holgura y también en validación (+0,008 contra v0, +0,007 contra v1). **Resiste al azar del pre-entrenamiento:** +0,006 a +0,008 en test y +0,004 a +0,008 en validación contra los tres v0, con el intervalo fuera del cero en las seis comparaciones. En T1 queda por debajo de v1 (−0,008). En las otras cinco tareas v1 y v1.1 empatan o difieren menos que el ruido.
- **Un pre-entrenamiento peor en su propia tarea no dio peores resultados.** v1 y v1.1 completan las variables de empleo peor que v0 (+0,11 y +0,16 nats), y aun así rinden igual o mejor que v0 en las tareas.
- **Sin pre-entrenamiento, los huecos no ayudan de forma clara.** El GRU con huecos empata con el GRU de v0 en 6 tareas y queda apenas abajo en T4.
- **Límite principal, ahora más acotado:** de v1 y de v1.1 sigue habiendo una sola corrida de pre-entrenamiento. La fase 4b midió el azar sólo en v0 (tres pre-entrenamientos); no se puede asegurar que v1 y v1.1 varíen igual. Lo que se afirma de T1 y T2c vale contra ese azar medido en v0.

## 1. Las tres versiones

### 1.1 Qué lee cada una

Las tres son el mismo modelo (transformer de 8,1 millones de parámetros, el de life2vec adaptado a la MLER), con el mismo corpus, las mismas personas y el mismo calendario de entrenamiento. Cambia cómo se escribe la historia de cada persona y cómo se pre-entrena.

| | v0 | v1 | v1.1 |
|---|---|---|---|
| Qué meses aparecen en la historia | sólo los meses con empleo registrado | todos los meses desde el primer registro hasta 2015-12 | igual que v1 |
| Mes sin registro | no se escribe (se deduce de las fechas) | un bloque de 2 tokens: `SINREG_INT` (hay un registro posterior) o `SINREG_SAL` (no lo hay) | igual que v1 |
| Vocabulario | 519 tokens | 521 | 521 |
| Tokens de eventos por persona, mediana (media) | 264 (426) | 508 (589) | 508 (589) |
| Parte de los tokens que son `SINREG` | — | 27,7 % | 27,7 % |
| MLM (adivinar tokens tapados): qué se tapa | 30 % de los tokens | 30 % de los tokens, incluidos los `SINREG` | la misma cantidad que v0; los `SINREG` nunca se tapan |
| SOP (detectar si el orden fue alterado): qué se permuta | bloques de meses | bloques del mismo largo, incluidos los `SINREG` | sólo los meses con empleo; los `SINREG` quedan fijos |
| Documento que ve el ajuste fino | historia sin huecos | historia con huecos | **idéntico al de v1** |

Dos consecuencias para leer este informe:

- **v1 contra v0 y v1.1 contra v0** responden la pregunta de origen: ¿ver los huecos mejora las tareas?
- **v1.1 contra v1** mide sólo el efecto del pre-entrenamiento. En el ajuste fino las dos leen exactamente los mismos documentos; lo único distinto son los pesos de partida.

### 1.2 Cómo llegó cada una a esta fase

| Pre-entrenamiento (150 épocas, semilla 0) | v0 | v1 | v1.1 |
|---|---|---|---|
| Duración en Mendieta | 5 h 8 min | ~5 h 25 min | ~5 h 30 min |
| Perplejidad del MLM en validación | 4,73 | 3,95 (no comparable: incluye `SINREG`, casi gratis) | 5,52 |
| Acierto del MLM | 47,8 % | 55,3 % (no comparable) | 44,8 % |
| Error al completar el empleo, mismos casos, contra v0 (nats) | referencia; otras semillas +0,009 y +0,017 | **+0,111** [+0,109, +0,113] | **+0,155** [+0,152, +0,157] |
| AUC del SOP en validación | 0,865 | 0,913 (con atajo) | 0,873 |
| AUC del SOP pareada, sin atajo | 0,759-0,776 (3 semillas) | 0,725 | 0,779 |

- **v1** tenía dos problemas en el pre-entrenamiento. El SOP se podía resolver con un atajo: un `SINREG` fuera de lugar delataba el 35 % de los documentos alterados. Y completaba las variables de empleo peor que v0.
- **v1.1** se hizo para probar si ese déficit venía de gastar objetivos en los `SINREG` («dilución»). No venía de ahí: sin `SINREG` como objetivos y con el SOP limpio, v1.1 completa el empleo todavía peor que v1. El SOP sí quedó arreglado.
- **Lo que se esperaba de esta fase.** El MLM y el SOP son tareas auxiliares. Lo que importa es si la representación sirve para T1 a T4. El diagnóstico dejó una predicción escrita: v1.1 debería rendir peor que v1 en personas con pocos huecos (sección 6).

## 2. Qué se corrió

64 corridas de ajuste fino en Mendieta, el 2026-11-09 entre las 15:12 y las 21:36 (hora de Argentina), partición `short`, una GPU A30 por corrida. Total: 30,8 h de GPU. Todas terminaron en un solo tramo, sin errores, y dejaron sus predicciones. No hubo que reencolar ninguna.

| Modelo | Tareas | Semillas | Corridas | Carpeta |
|---|---|---|---|---|
| Transformer v1.1 | las 7 | 0, 1, 2 | 21 | `v1_1/runs/<corrida>` |
| Transformer v1 | las 7 | 0, 1, 2 | 21 | `v1_1/runs/v1pre/<corrida>` |
| GRU con huecos | T1 a T4 | 0, 1, 2 | 12 | `v1_1/runs/<corrida>` |
| GRU con huecos | T2c, T3d, T4c | 0 | 3 | `v1_1/runs/<corrida>` |
| Transformer sin pre-entrenar, con huecos | las 7 | 0 | 7 | `v1_1/runs/<corrida>` |

- **Mismo ajuste fino que v0.** Las configuraciones son las de v0 con `grilla: true`. T1 usa lr 0,001, como la corrida de v0 elegida por validación. Las semillas coinciden con las de v0 en cada tipo de modelo.
- **El transformer de v1 se ajustó con el código de `v1_1/`** apuntando al pre-entrenado de v1. Las opciones nuevas de v1.1 sólo actúan en el pre-entrenamiento, así que el ajuste fino es el mismo.
- **El GRU y el transformer sin pre-entrenar sirven para v1 y v1.1**: no usan pre-entrenamiento y los documentos son los mismos.
- **Las líneas de base tabulares son las de v0** (`v0/runs/t*_tab`, `t*_tabt`). No dependen de cómo se escribe la historia.

### Las tareas

| Tarea | Qué predice | Métrica | Test | Validación | Clases en test |
|---|---|---|---|---|---|
| T1 | Si sale del empleo registrado (2019) | AUL | 18.337 | 18.303 | sale 16,5 % |
| T2 | Quintil salarial de 2019 | QWK | 15.250 | 15.314 | ~20 % cada quintil |
| T3 | Si cambia de rama (letra) | AUL | 15.316 | 15.391 | cambia 11,0 % |
| T4 | Si pasa a una empresa más chica, igual o más grande | AUC macro | 15.317 | 15.392 | 9,6 / 81,3 / 9,2 % |
| T2c | Si el quintil baja, queda o sube | AUC macro | 15.250 | 15.314 | 14,8 / 63,0 / 22,2 % |
| T3d | A qué rama va quien cambia (5 destinos y «otras») | AUC macro | 1.683 | 1.736 | de 9,9 a 30,5 % |
| T4c | Si cambia el tamaño de empresa, sí o no | AUL | 15.317 | 15.392 | cambia 18,7 % |

AUL y AUC miden si el modelo ordena bien a las personas (0,5 es azar en la AUC). QWK mide el acuerdo entre el quintil predicho y el real (1 es perfecto).

### Cómo entrenaron

Medias por tipo de modelo, sobre todas las tareas. Detalle por corrida en `fase4/corridas.md`.

| Modelo | Corridas | Épocas (media) | Secuencias/s | Miles de tokens/s | Minutos (mín-máx) |
|---|---|---|---|---|---|
| Transformer v0 | 21 | 19,0 | 171 | 140 | sin registro local |
| Transformer v1 | 21 | 18,0 | 165 | 143 | 27 (12-40) |
| Transformer v1.1 | 21 | 16,4 | 165 | 143 | 25 (12-40) |
| GRU v0 | 15 | 14,7 | 118 | 96 | sin registro local |
| GRU con huecos | 15 | 15,1 | 109 | 96 | 35 (19-54) |
| Sin pre-entrenar v0 | 7 | 16,9 | 175 | 142 | sin registro local |
| Sin pre-entrenar con huecos | 7 | 16,7 | 165 | 143 | 26 (6-56) |

- **El costo casi no cambia.** Con huecos se procesan un 4 % menos de secuencias por segundo (8 % en el GRU) y la misma cantidad de tokens. La memoria pico es la misma (18,0 GiB el transformer, 1,6 el GRU). En las cohortes de las tareas las historias crecen poco: en T1 la mediana pasa de 732 a 802 tokens.
- **v1 y v1.1 no necesitan más épocas que v0.** La parada temprana corta a una cantidad parecida o menor.
- **Estimación mía que falló:** en el plan calculé 45-60 h de GPU y de dos a cuatro días. Fueron 30,8 h y poco más de 6 horas de reloj.

### Verificaciones

- Las 64 configuraciones son iguales a las de su par de v0, salvo `grilla`, el modelo de partida y la carpeta de salida.
- Cada corrida arrancó del pre-entrenado correcto. Se comprobó en los pesos: los embeddings congelados de cada modelo final coinciden con los del pre-entrenado de v1.1 (21 corridas), con los de v1 (21) o con ninguno (7 sin pre-entrenar).
- Las personas de validación y de test son las mismas que en v0 en todas las corridas. Las probabilidades son válidas y las semillas dan predicciones distintas.
- El código que corrió en Mendieta es idéntico al local.
- El recorte a 2.560 tokens afecta a 60 de 18.337 personas del test de T1, igual que en v0.
- `tests/test_fase4.py` prueba el ajuste fino con huecos de punta a punta. Suite: 219 tests pasan y 6 se saltean.
- Las diferencias que calcula `fase4_detalle.py` coinciden con las de `comparar_versiones.py`.

## 3. Cómo se leen las diferencias

**Lo que fijó el plan, antes de correr:**

- **Valor de cada modelo:** media de sus semillas sobre el test, con intervalo del 95 % por bootstrap estratificado por clase (1.000 remuestreos).
- **Diferencia pareada:** en cada remuestreo se usan las mismas personas para los dos modelos. Si el intervalo no incluye el cero, hay diferencia; si lo incluye, empate. En las tablas, `*` marca que lo excluye.
- **Ruido de semilla:** el intervalo pareado mide cuánto cambia la diferencia al cambiar las personas, no al re-entrenar. Por eso se mira también cuánto varía cada versión entre sus 3 semillas.

**La regla de ruido del plan era ambigua** (error mío al escribirla): «una diferencia menor que ese rango se lee como empate». Admite dos lecturas, e informo las dos:

- **A, rangos separados:** las 3 semillas de una versión quedan todas por encima de las 3 de la otra. Equivale a que los 9 pares de semillas den el mismo signo.
- **B, más estricta:** la diferencia supera el ancho del rango de semillas más ancho de las dos versiones.

**Lo que agrego ahora, después de ver los resultados:**

- **Repetición en validación.** Cada corrida guardó también sus predicciones sobre las personas de validación, que son otras ~15.000-18.000 personas. Si una diferencia es real, tiene que aparecer en las dos muestras. Aviso: la validación se usó para elegir la mejor época de cada corrida, así que sus valores son algo optimistas para todos los modelos neuronales por igual. Entre versiones la comparación es pareja; contra las tabulares favorece un poco a los transformers.
- **Etiquetas que uso en el informe**, definidas así:
  - **Firme:** el intervalo excluye el cero en test y en validación, y los rangos de semillas están separados en las dos.
  - **Probable:** el intervalo excluye el cero en test y el signo se repite en validación, pero falla alguna de las otras condiciones.
  - **Empate:** el resto.

Estas etiquetas no estaban en el plan. El veredicto sobre el criterio de éxito (sección 5) lo doy primero con la regla del plan y después con esta lectura.

## 4. Los tres transformers

### 4.1 Valores

Media de 3 semillas [IC 95 %] en test; entre paréntesis, la media en validación.

| Tarea (métrica) | v0 | v1 | v1.1 |
|---|---|---|---|
| T1 (AUL) | 0,619 [0,611, 0,628] (0,612) | **0,628** [0,621, 0,637] (0,622) | 0,621 [0,613, 0,629] (0,615) |
| T2 (QWK) | 0,830 [0,824, 0,837] (0,828) | 0,830 [0,824, 0,837] (0,831) | 0,830 [0,824, 0,836] (0,831) |
| T3 (AUL) | 0,725 [0,715, 0,736] (0,711) | **0,732** [0,722, 0,743] (0,716) | 0,727 [0,717, 0,738] (0,711) |
| T4 (AUC macro) | 0,772 [0,767, 0,779] (0,767) | **0,778** [0,772, 0,784] (0,771) | **0,777** [0,771, 0,783] (0,770) |
| T2c (AUC macro) | 0,741 [0,736, 0,747] (0,740) | 0,743 [0,737, 0,748] (0,743) | **0,749** [0,744, 0,754] (0,748) |
| T3d (AUC macro) | 0,659 [0,644, 0,674] (0,677) | 0,668 [0,653, 0,683] (0,686) | 0,672 [0,657, 0,686] (0,680) |
| T4c (AUL) | 0,702 [0,695, 0,710] (0,694) | 0,700 [0,693, 0,708] (0,692) | 0,701 [0,693, 0,708] (0,691) |

### 4.2 Semilla por semilla

Métrica principal en test (semillas 0, 1 y 2).

| Tarea | v0 | v1 | v1.1 |
|---|---|---|---|
| T1 | 0,6128 / 0,6221 / 0,6212 | 0,6263 / 0,6292 / 0,6298 | 0,6138 / 0,6248 / 0,6235 |
| T2 | 0,8297 / 0,8289 / 0,8303 | 0,8311 / 0,8306 / 0,8292 | 0,8284 / 0,8304 / 0,8303 |
| T3 | 0,7266 / 0,7249 / 0,7229 | 0,7318 / 0,7365 / 0,7290 | 0,7271 / 0,7294 / 0,7243 |
| T4 | 0,7733 / 0,7711 / 0,7730 | 0,7792 / 0,7748 / 0,7813 | 0,7742 / 0,7769 / 0,7805 |
| T2c | 0,7412 / 0,7429 / 0,7403 | 0,7449 / 0,7410 / 0,7419 | 0,7490 / 0,7503 / 0,7481 |
| T3d | 0,6473 / 0,6676 / 0,6625 | 0,6639 / 0,6732 / 0,6675 | 0,6703 / 0,6690 / 0,6759 |
| T4c | 0,7030 / 0,7009 / 0,7035 | 0,7015 / 0,6990 / 0,7002 | 0,6976 / 0,7010 / 0,7035 |

En T1 la semilla 0 queda baja tanto en v0 (0,613) como en v1.1 (0,614); las de v1 son parejas. En T3d una versión varía entre semillas hasta 0,020, más que cualquier diferencia entre versiones.

### 4.3 Diferencias y su firmeza

Diferencia pareada [IC 95 %] en test y en validación. «Pares» = de los 9 pares de semillas (3 × 3), cuántos dan el signo de la diferencia, en test / en validación. «B» = si la diferencia supera el ancho del rango de semillas, en test / en validación.

| Tarea | Comparación | Test | Validación | Pares | B | Veredicto |
|---|---|---|---|---|---|---|
| T1 | v1 − v0 | +0,010 [+0,005, +0,014] * | +0,010 [+0,006, +0,014] * | 9 / 9 | sí (por 0,0003) / sí | **firme: v1 mejor** |
| T1 | v1.1 − v0 | +0,002 [−0,002, +0,006] | +0,003 [−0,001, +0,008] | 7 / 7 | no / no | empate |
| T1 | v1.1 − v1 | −0,008 [−0,011, −0,004] * | −0,007 [−0,010, −0,003] * | 9 / 9 | no / sí | **firme: v1 mejor** |
| T2 | v1 − v0 | +0,001 [−0,001, +0,003] | +0,002 [+0,000, +0,004] * | 7 / 8 | no / no | empate |
| T2 | v1.1 − v0 | +0,000 [−0,002, +0,002] | +0,002 [+0,000, +0,004] * | 5 / 7 | no / no | empate |
| T2 | v1.1 − v1 | −0,001 [−0,002, +0,001] | +0,000 [−0,002, +0,002] | 7 / 5 | no / no | empate |
| T3 | v1 − v0 | +0,008 [+0,003, +0,012] * | +0,005 [+0,000, +0,009] * | 9 / 8 | sí (por 0,0001) / no | probable: v1 mejor |
| T3 | v1.1 − v0 | +0,002 [−0,003, +0,007] | +0,000 [−0,004, +0,004] | 7 / 4 | no / no | empate |
| T3 | v1.1 − v1 | −0,005 [−0,010, −0,001] * | −0,005 [−0,009, −0,000] * | 8 / 9 | no / sí | probable: v1 mejor |
| T4 | v1 − v0 | +0,006 [+0,003, +0,009] * | +0,004 [+0,001, +0,007] * | 9 / 9 | no / sí | **firme: v1 mejor** |
| T4 | v1.1 − v0 | +0,005 [+0,002, +0,008] * | +0,003 [−0,000, +0,006] | 9 / 9 | no / sí | probable: v1.1 mejor |
| T4 | v1.1 − v1 | −0,001 [−0,004, +0,002] | −0,001 [−0,004, +0,002] | 6 / 7 | no / no | empate |
| T2c | v1 − v0 | +0,001 [−0,002, +0,004] | +0,003 [+0,001, +0,006] * | 6 / 9 | no / no | empate |
| T2c | v1.1 − v0 | +0,008 [+0,005, +0,010] * | +0,008 [+0,005, +0,010] * | 9 / 9 | sí / sí | **firme: v1.1 mejor** |
| T2c | v1.1 − v1 | +0,007 [+0,004, +0,009] * | +0,004 [+0,002, +0,007] * | 9 / 9 | sí / sí | **firme: v1.1 mejor** |
| T3d | v1 − v0 | +0,009 [−0,002, +0,020] | +0,008 [−0,002, +0,018] | 7 / 7 | no / no | empate |
| T3d | v1.1 − v0 | +0,013 [+0,002, +0,023] * | +0,003 [−0,009, +0,012] | 9 / 6 | no / no | empate (no se repite) |
| T3d | v1.1 − v1 | +0,004 [−0,005, +0,013] | −0,006 [−0,015, +0,004] | 7 / 7 | no / no | empate |
| T4c | v1 − v0 | −0,002 [−0,005, +0,000] | −0,002 [−0,004, +0,001] | 8 / 8 | no / no | empate |
| T4c | v1.1 − v0 | −0,002 [−0,004, +0,001] | −0,003 [−0,005, −0,000] * | 5 / 8 | no / no | empate |
| T4c | v1.1 − v1 | +0,000 [−0,002, +0,003] | −0,001 [−0,003, +0,001] | 5 / 7 | no / no | empate |

Lectura:

- **Cuatro diferencias firmes:** v1 mejor que v0 y que v1.1 en T1; v1 mejor que v0 en T4; v1.1 mejor que v0 y que v1 en T2c.
- **Tres probables:** v1 mejor que v0 y que v1.1 en T3; v1.1 mejor que v0 en T4.
- **La mejora de v1.1 en T3d no se sostiene.** En test da +0,013 y en validación +0,003. Con 1.683 personas y tanta variación entre semillas, T3d no distingue versiones.
- **T2 es un empate.** En validación las dos versiones con huecos quedan +0,002 arriba; es una diferencia mínima y los rangos de semillas se superponen.
- **T4c: empate, con signo negativo en las cuatro mediciones** (entre −0,002 y −0,003). Es la única tarea donde las versiones con huecos no quedan arriba. La diferencia es menor que la variación entre semillas, pero la anoto: es coherente con lo que se ve dentro de T4 (sección 4.5).
- **Ninguna versión con huecos empeora de forma significativa** en test en ninguna tarea.

### 4.4 Otras métricas

Media de semillas en test y diferencia pareada [IC 95 %]. El detalle de validación está en `detalle.json`.

| Tarea | Métrica | v0 | v1 | v1.1 | v1 − v0 | v1.1 − v0 | v1.1 − v1 |
|---|---|---|---|---|---|---|---|
| T1 | AUC | 0,642 | 0,654 | 0,645 | +0,012 [+0,006, +0,017] * | +0,002 [−0,003, +0,007] | −0,009 [−0,013, −0,005] * |
| T1 | PR-AUC | 0,257 | 0,264 | 0,264 | +0,007 [+0,001, +0,013] * | +0,008 [+0,002, +0,013] * | +0,000 [−0,005, +0,006] |
| T1 | C-MCC | 0,143 | 0,169 | 0,158 | +0,026 [+0,017, +0,034] * | +0,014 [+0,005, +0,024] * | −0,012 [−0,020, −0,004] * |
| T2 | MAE (menor es mejor) | 0,439 | 0,435 | 0,436 | −0,004 [−0,007, +0,000] | −0,003 [−0,006, +0,001] | +0,001 [−0,002, +0,004] |
| T2 | AUC macro | 0,890 | 0,891 | 0,891 | +0,001 [+0,000, +0,002] * | +0,001 [+0,000, +0,002] * | +0,000 [−0,000, +0,001] |
| T3 | AUC | 0,753 | 0,761 | 0,755 | +0,009 [+0,004, +0,013] * | +0,002 [−0,003, +0,007] | −0,006 [−0,011, −0,001] * |
| T3 | PR-AUC | 0,278 | 0,288 | 0,281 | +0,010 [+0,000, +0,018] * | +0,003 [−0,006, +0,011] | −0,007 [−0,015, +0,002] |
| T3 | C-MCC | 0,244 | 0,255 | 0,245 | +0,010 [+0,002, +0,019] * | +0,000 [−0,010, +0,009] | −0,010 [−0,019, −0,001] * |
| T4 | QWK | 0,227 | 0,244 | 0,233 | +0,017 [+0,007, +0,025] * | +0,006 [−0,004, +0,015] | −0,011 [−0,020, −0,001] * |
| T4 | MAE (menor es mejor) | 0,542 | 0,476 | 0,465 | −0,067 [−0,071, −0,061] * | −0,077 [−0,082, −0,072] * | −0,011 [−0,016, −0,006] * |
| T4 | F1 macro | 0,416 | 0,450 | 0,453 | +0,034 [+0,029, +0,038] * | +0,037 [+0,033, +0,042] * | +0,004 [−0,001, +0,008] |
| T4 | Exactitud balanceada | 0,598 | 0,607 | 0,597 | +0,009 [+0,001, +0,016] * | −0,001 [−0,009, +0,007] | −0,009 [−0,016, −0,002] * |
| T2c | MAE (menor es mejor) | 0,561 | 0,564 | 0,552 | +0,004 [−0,002, +0,010] | −0,009 [−0,015, −0,003] * | −0,012 [−0,018, −0,007] * |
| T2c | F1 macro | 0,492 | 0,493 | 0,498 | +0,001 [−0,004, +0,006] | +0,007 [+0,002, +0,011] * | +0,005 [+0,001, +0,009] * |
| T3d | F1 macro | 0,289 | 0,311 | 0,301 | +0,022 [+0,006, +0,038] * | +0,013 [−0,002, +0,027] | −0,009 [−0,024, +0,005] |
| T3d | Exactitud balanceada | 0,315 | 0,334 | 0,328 | +0,019 [+0,002, +0,036] * | +0,013 [−0,004, +0,029] | −0,007 [−0,023, +0,009] |
| T4c | AUC | 0,749 | 0,746 | 0,747 | −0,003 [−0,006, +0,000] | −0,002 [−0,005, +0,001] | +0,001 [−0,002, +0,003] |
| T4c | PR-AUC | 0,387 | 0,381 | 0,381 | −0,005 [−0,012, +0,001] | −0,006 [−0,013, +0,002] | −0,000 [−0,006, +0,006] |

- **Las métricas que miden el orden cuentan lo mismo que la principal:** v1 arriba en T1 y T3, v1.1 arriba en T2c, empate en T2 y T4c.
- **Las que dependen de un umbral (C-MCC, MAE, F1) hay que leerlas con cuidado.** Cambian sobre todo según cuántas veces el modelo elige la clase mayoritaria, y eso varía mucho de una semilla a otra:
  - En T4, v0 predice «igual» para el 39 % de las personas (42, 46 y 30 % según la semilla); v1, para el 47 %; v1.1, para el 49 %. La clase real «igual» es el 81 %. De ahí sale casi toda la caída del MAE, de 0,54 a 0,47. La exactitud balanceada, que no premia eso, casi no cambia.
  - En T1, v0 marca como «sale» al 46-60 % de las personas; v1, al 39-41 %; v1.1, al 30-40 %. La tasa real es 16,5 %. El C-MCC sube en parte por eso.
  - **No las tomo como evidencia de mejor predicción.** Son un cambio de calibración. Que las versiones con huecos queden más cerca de las proporciones reales es un dato a favor, pero menor.

### 4.5 Tarea por tarea

**T1, salida del empleo registrado.** Es la tarea que motivó v1.

- v1 sube la AUL en +0,010 en test y en validación, con las 3 semillas de v1 por encima de las 3 de v0 en las dos muestras.
- Con la etiqueta de 2021 (la misma predicción, evaluada contra quién salió en 2021) el resultado se repite: v1 − v0 da +0,008 [+0,004, +0,012] en test y +0,011 [+0,008, +0,015] en validación.
- v1.1 empata con v0 y queda −0,008 debajo de v1, también en las dos muestras y con las dos etiquetas.
- La mejora de v1 no depende de una semilla: las suyas van de 0,626 a 0,630, todas por encima de la mejor de v0 (0,622).

**T2, quintil salarial.** Las tres versiones dan 0,830. Es la tarea más fácil (el quintil pasado dice casi todo) y la que menos margen deja.

**T3, cambio de rama.** v1 queda +0,008 arriba en test y +0,005 en validación. La AUC y el C-MCC acompañan. En validación los rangos de semillas se tocan (8 de 9 pares), por eso lo dejo en «probable». v1.1 empata con v0.

**T4, cambio de tamaño de empresa.** Las dos versiones con huecos mejoran, v1 con más claridad. Mirando la AUC de cada clase por separado en test:

| Clase | v0 | v1 − v0 | v1.1 − v0 |
|---|---|---|---|
| pasa a una más chica | 0,736 | +0,013 [+0,007, +0,019] * | +0,010 [+0,005, +0,017] * |
| queda igual | 0,752 | −0,003 [−0,006, −0,000] * | −0,002 [−0,004, +0,001] |
| pasa a una más grande | 0,829 | +0,008 [+0,004, +0,012] * | +0,005 [+0,001, +0,010] * |

**La ganancia está en distinguir hacia dónde se mueve la persona, no en saber si se mueve.** En validación pasa lo mismo (+0,011 *, −0,002 y +0,004 * para v1). Esto explica T4c, que pregunta sólo si hay cambio: ahí las versiones con huecos no ganan y quedan apenas abajo.

**T2c, dirección del cambio de quintil.** v1.1 mejora las tres clases: «baja» +0,015 *, «queda» +0,002, «sube» +0,006 *. v1 mejora «baja» (+0,010 *) y empeora un poco «queda» (−0,004 *), con lo que el total empata con v0. El patrón de v1 se parece al de T4: mejor en la dirección, no en si hay cambio.

**T3d, destino de quien cambia de rama.** Todas las diferencias entre versiones quedan dentro del ruido. En test v1.1 parece +0,013 arriba; en validación, +0,003. La única clase con una diferencia clara en test (el quinto destino, +0,040 * para v1) da −0,020 en validación.

**T4c, cambia de tamaño sí o no.** Empate, con las versiones con huecos entre 0,002 y 0,003 por debajo de v0.

### 4.6 Cuánto se parecen las predicciones

Para ver si las versiones son «el mismo modelo con otro ruido» o modelos distintos, comparo las predicciones de a pares de corridas. En las tareas binarias, correlación de rangos del puntaje; en las multiclase, fracción de personas con la misma clase más probable.

| Tarea | Dos semillas de v0 | Dos de v1 | Dos de v1.1 | v0 con v1 | v0 con v1.1 | v1 con v1.1 |
|---|---|---|---|---|---|---|
| T1 | 0,876 | 0,868 | 0,841 | 0,803 | 0,782 | 0,827 |
| T2 | 0,913 | 0,929 | 0,928 | 0,901 | 0,901 | 0,914 |
| T3 | 0,933 | 0,930 | 0,924 | 0,881 | 0,873 | 0,884 |
| T4 | 0,785 | 0,825 | 0,806 | 0,769 | 0,757 | 0,795 |
| T2c | 0,852 | 0,857 | 0,840 | 0,796 | 0,801 | 0,812 |
| T3d | 0,585 | 0,551 | 0,504 | 0,478 | 0,474 | 0,489 |
| T4c | 0,961 | 0,956 | 0,952 | 0,932 | 0,928 | 0,933 |

- **Dos versiones se parecen menos entre sí que dos semillas de la misma versión**, en todas las tareas. Cambiar de versión mueve las predicciones más que re-entrenar.
- **v1 y v1.1 se parecen más entre sí que cualquiera de las dos a v0.** Es razonable: leen los mismos documentos.
- **En T3d dos corridas coinciden en la clase de sólo la mitad de las personas.** Confirma que esa tarea es demasiado ruidosa para comparar versiones.

## 5. El criterio de éxito de v1

`PLAN_v1.md`: T1 mejora respecto de v0 y alcanza a la logística con variables de tiempo (AUL 0,634), sin que T2, T3 y T4 empeoren. «Alcanza» quedó definido como no quedar significativamente por debajo.

### Con la regla del plan (test)

| Condición | v1 | v1.1 |
|---|---|---|
| T1 mejora respecto de v0 | **Sí**: +0,010 [+0,005, +0,014] | **No**: +0,002 [−0,002, +0,006] |
| T1 alcanza a la logística con tiempo | **Sí, por poco**: −0,006 [−0,013, +0,001] | **No**: −0,014 [−0,020, −0,007] |
| T2, T3 y T4 no empeoran | Sí: empate, mejora y mejora | Sí: empate, empate y mejora |
| **Criterio** | **Cumplido, por margen estrecho** | **No cumplido** |

### Lo que agrega la validación

Distancia de cada transformer a la logística con tiempo en T1:

| | v0 | v1 | v1.1 |
|---|---|---|---|
| Test, etiqueta 2019 | −0,016 [−0,023, −0,009] * | −0,006 [−0,013, +0,001] | −0,014 [−0,020, −0,007] * |
| Validación, etiqueta 2019 | −0,019 [−0,026, −0,012] * | −0,009 [−0,016, −0,002] * | −0,016 [−0,022, −0,008] * |
| Test, etiqueta 2021 | −0,005 [−0,011, +0,001] | +0,003 [−0,004, +0,009] | −0,005 [−0,011, +0,001] |
| Validación, etiqueta 2021 | −0,012 [−0,019, −0,006] * | −0,001 [−0,007, +0,005] | −0,009 [−0,014, −0,003] * |

- **La primera condición es firme.** v1 mejora T1 en +0,010 en las cuatro filas (de +0,008 a +0,011).
- **La segunda no lo es.** En test el extremo superior del intervalo es +0,001; en validación, con la etiqueta principal, v1 queda significativamente por debajo. Y en validación la comparación favorece al transformer, porque su mejor época se eligió ahí. Con la etiqueta de 2021 empata en las dos muestras.
- **Lo que se puede decir con seguridad:** v1 recorta entre la mitad y dos tercios de la distancia con la logística (de −0,016 a −0,006 en test; de −0,019 a −0,009 en validación). No se puede decir que la cierre.
- **Sobre la hipótesis de origen.** La idea era que el transformer de v0 no aprovechaba la información de los huecos y que por eso la logística con variables de tiempo le ganaba. El resultado es compatible con esa idea, pero sólo en parte: aun viendo los huecos, el transformer no supera a una logística que los recibe ya resumidos.

### Contra la mejor línea de base tabular de cada tarea

La línea de base se elige mirando el test, lo que la favorece. Diferencia en test [IC 95 %]; entre paréntesis, en validación.

| Tarea | Mejor tabular | v0 | v1 | v1.1 |
|---|---|---|---|---|
| T1 | logística con tiempo, 0,634 | −0,016 * (−0,019 *) | −0,006 (−0,009 *) | −0,014 * (−0,016 *) |
| T2 | logística con estado, 0,822 | +0,007 * (+0,008 *) | +0,008 * (+0,010 *) | +0,008 * (+0,011 *) |
| T3 | logística con tiempo, 0,731 | −0,006 (−0,007) | +0,001 (−0,003) | −0,004 (−0,007) |
| T4 | logística con estado y tiempo, 0,741 | +0,031 * (+0,032 *) | +0,037 * (+0,036 *) | +0,036 * (+0,034 *) |
| T2c | logística con tiempo, 0,677 | +0,065 * (+0,059 *) | +0,066 * (+0,062 *) | +0,073 * (+0,066 *) |
| T3d | logística con estado y tiempo, 0,667 | −0,008 (−0,002) | +0,001 (+0,006) | +0,005 (+0,001) |
| T4c | logística con tiempo, 0,688 | +0,014 * (+0,019 *) | +0,012 * (+0,017 *) | +0,013 * (+0,016 *) |

**El cuadro general de v0 no cambia con los huecos.** El transformer gana con claridad en T4, T2c y T4c, por poco en T2, empata en T3 y T3d y pierde en T1. Lo que cambia es el tamaño de la derrota en T1.

## 6. Según los huecos de la persona

Las personas de test se agrupan por la fracción de meses sin registro de su historia. El grupo «ninguno» recibe exactamente el mismo documento en las tres versiones.

### La predicción escrita antes de correr

El diagnóstico del pre-entrenamiento encontró que v1.1 completa el empleo peor que v1 en personas con pocos huecos (+0,064 nats sin huecos) y mejor en personas con muchos (−0,039 con 70-100 %). El plan dejó escrito: **si eso se traslada a las tareas, v1.1 − v1 debería ser negativa con pocos huecos y cero o positiva con muchos.**

Diferencia v1.1 − v1 por grupo, en test (`*` = el IC excluye el cero):

| Tarea | ninguno | hasta 10 % | 10-30 % | 30-50 % | 50-70 % | 70-100 % |
|---|---|---|---|---|---|---|
| T1 | −0,008 * | −0,011 * | −0,009 * | −0,011 * | −0,002 | −0,005 |
| T2 | +0,000 | −0,001 | −0,003 | −0,002 | +0,001 | +0,025 * |
| T3 | −0,003 | −0,010 | −0,003 | −0,003 | −0,012 | −0,013 |
| T4 | −0,000 | −0,004 | −0,000 | +0,001 | −0,009 | +0,002 |
| T2c | +0,006 * | +0,008 * | +0,008 * | +0,004 | +0,001 | +0,011 |
| T3d | +0,001 | −0,008 | +0,005 | +0,012 | +0,009 | −0,013 |
| T4c | −0,000 | −0,001 | +0,004 | −0,001 | +0,005 | −0,013 |

Personas por grupo en T1: 6.428, 4.114, 3.903, 2.305, 1.200 y 387. En T2, T3, T4, T2c y T4c: unas 5.400, 3.600, 3.300, 1.850, 900 y 250. En T3d: 427, 339, 456, 269, 148 y 44.

- **En T1 la predicción se cumple en su primera mitad.** v1.1 pierde entre 0,008 y 0,011 en los cuatro grupos de hasta 50 % de huecos, y menos en los dos de más huecos. No se puede afirmar que ahí la diferencia desaparezca: son grupos chicos y sus intervalos incluyen también −0,010.
- **En las otras tareas no aparece.** En T2c, v1.1 gana justamente con pocos huecos, al revés de lo previsto. En T3 el signo es negativo en todos los grupos y ninguno es significativo.
- **Lectura:** el déficit de v1.1 al completar el empleo tiene consecuencias en T1, pero «peor MLM, peor tarea» no es una regla general.
- **Comparaciones múltiples.** Entre tareas, comparaciones y grupos hay 168 intervalos; por azar se esperan unos 8 que excluyan el cero. El +0,025 de T2 con 70-100 % de huecos (249 personas) lo leo así.

### T1 en detalle

AUL por grupo (media de semillas) y diferencias contra v0:

| Grupo | Personas | Sale | v0 | v1 | v1.1 | Logística con tiempo | v1 − v0 | v1.1 − v0 |
|---|---|---|---|---|---|---|---|---|
| ninguno | 6.428 | 15,9 % | 0,631 | 0,636 | 0,628 | 0,634 | +0,005 [−0,002, +0,011] | −0,004 [−0,010, +0,003] |
| hasta 10 % | 4.114 | 12,6 % | 0,595 | 0,602 | 0,591 | 0,615 | +0,006 [−0,003, +0,016] | −0,005 [−0,015, +0,005] |
| 10-30 % | 3.903 | 15,2 % | 0,620 | 0,624 | 0,616 | 0,627 | +0,004 [−0,005, +0,013] | −0,005 [−0,014, +0,005] |
| 30-50 % | 2.305 | 19,9 % | 0,594 | 0,607 | 0,597 | 0,612 | +0,013 [+0,003, +0,025] * | +0,003 [−0,009, +0,015] |
| 50-70 % | 1.200 | 24,2 % | 0,558 | 0,557 | 0,555 | 0,569 | −0,001 [−0,015, +0,013] | −0,003 [−0,018, +0,012] |
| 70-100 % | 387 | 35,1 % | 0,614 | 0,604 | 0,599 | 0,614 | −0,011 [−0,031, +0,009] | −0,015 [−0,038, +0,007] |

- **La ganancia de v1 no está concentrada en quienes tienen muchos huecos.** Aparece en los cuatro grupos de hasta 50 %, incluido el de personas sin ningún hueco, cuyos documentos son idénticos a los de v0. En los dos grupos de más huecos no hay ganancia.
- **Es lo mismo que mostró el diagnóstico del pre-entrenamiento:** lo que cambia no es cómo se procesa un documento con huecos, es lo que el modelo aprendió con todo el corpus.
- **La logística con tiempo gana en todos los grupos salvo en el de sin huecos**, donde v1 la iguala (0,636 contra 0,634). Su ventaja es mayor en personas con algunos huecos (hasta 10 %: +0,013 sobre v1).
- **Nota sobre la suma.** Por grupo, v1.1 queda algo debajo de v0 en casi todos, pero en el total queda +0,002 arriba. No es contradictorio: la AUL del total también depende de ordenar bien a personas de grupos distintos entre sí, y la tasa de salida va de 13 % a 35 % según el grupo.

En las demás tareas no hay un patrón por grupo que se sostenga. Las tablas completas, con v1 − v0, v1.1 − v0 y el GRU, están en `fase4/<tarea>.md`, y los niveles por grupo en `detalle.json`.

## 7. La codificación sin pre-entrenamiento

### GRU

Media de semillas en test (rango entre semillas) y diferencia pareada; última columna, medias en validación (v0 → con huecos).

| Tarea | GRU v0 | GRU con huecos | Diferencia [IC 95 %] | Validación | Veredicto |
|---|---|---|---|---|---|
| T1 | 0,616 (0,614-0,619) | 0,618 (0,617-0,619) | +0,002 [−0,001, +0,005] | 0,610 → 0,611 | empate |
| T2 | 0,828 (0,826-0,829) | 0,826 (0,823-0,828) | −0,001 [−0,003, +0,000] | 0,828 → 0,827 | empate |
| T3 | 0,702 (0,701-0,703) | 0,699 (0,696-0,703) | −0,003 [−0,006, +0,000] | 0,687 → 0,685 | empate |
| T4 | 0,746 (0,745-0,747) | 0,743 (0,741-0,747) | −0,003 [−0,005, −0,001] * | 0,740 → 0,736 | posible pérdida chica |
| T2c | 0,707 | 0,709 | +0,002 [−0,000, +0,005] | 0,709 → 0,712 | empate (1 semilla) |
| T3d | 0,652 | 0,657 | +0,005 [−0,002, +0,012] | 0,671 → 0,680 | empate (1 semilla) |
| T4c | 0,682 | 0,683 | +0,001 [−0,001, +0,003] | 0,673 → 0,672 | empate (1 semilla) |

- **El GRU no saca nada de los huecos.** Ya recibía la fecha de cada evento, así que el hueco estaba implícito.
- **En T4 queda apenas abajo.** En test los rangos de semillas se superponen, pero en validación las tres semillas con huecos (0,734 a 0,738) quedan debajo de las tres de v0 (0,739 a 0,740). No tengo intervalo para la validación del GRU. Lo anoto como posible pérdida de 0,003-0,004.
- **Contraste con el transformer:** en T4 el transformer con huecos gana y el GRU con huecos no. La ganancia del transformer viene de la combinación de huecos y pre-entrenamiento.

### Transformer sin pre-entrenar

Una semilla de cada lado. Test y diferencia pareada; última columna, validación (v0 → con huecos).

| Tarea | v0 | Con huecos | Diferencia [IC 95 %] | Validación |
|---|---|---|---|---|
| T1 | 0,563 | 0,580 | +0,017 [+0,011, +0,024] * | 0,553 → 0,572 |
| T2 | 0,745 | 0,757 | +0,012 [+0,006, +0,018] * | 0,739 → 0,757 |
| T3 | 0,639 | 0,637 | −0,002 [−0,009, +0,006] | 0,626 → 0,631 |
| T4 | 0,686 | 0,679 | −0,007 [−0,009, −0,005] * | 0,683 → 0,677 |
| T2c | 0,562 | 0,564 | +0,003 [−0,001, +0,007] | 0,567 → 0,569 |
| T3d | 0,574 | 0,572 | −0,003 [−0,016, +0,011] | 0,576 → 0,577 |
| T4c | 0,657 | 0,662 | +0,005 [+0,001, +0,009] * | 0,650 → 0,655 |

- Los signos de test se repiten en validación: mejor con huecos en T1, T2 y T4c; peor en T4.
- **No se puede separar del ruido de semilla**, porque hay una sola corrida de cada lado y este modelo es inestable. En T2 usó las 35 épocas sin converger, en v0 y acá. En T3, T2c y T3d paró entre las épocas 6 y 14 con un nivel muy bajo. Lo dejo como descripción.

### Cuánto aporta el pre-entrenamiento

Transformer pre-entrenado menos el mismo transformer sin pre-entrenar, dentro de cada codificación, en test. Todos los intervalos excluyen el cero.

| Tarea | v0 | v1 | v1.1 |
|---|---|---|---|
| T1 | +0,056 [+0,046, +0,065] | +0,049 [+0,041, +0,057] | +0,041 [+0,033, +0,048] |
| T2 | +0,085 [+0,078, +0,091] | +0,074 [+0,068, +0,079] | +0,073 [+0,067, +0,079] |
| T3 | +0,086 [+0,074, +0,098] | +0,095 [+0,083, +0,110] | +0,090 [+0,076, +0,102] |
| T4 | +0,086 [+0,080, +0,092] | +0,099 [+0,093, +0,105] | +0,098 [+0,091, +0,104] |
| T2c | +0,180 [+0,171, +0,188] | +0,178 [+0,170, +0,187] | +0,185 [+0,177, +0,193] |
| T3d | +0,085 [+0,066, +0,104] | +0,097 [+0,079, +0,115] | +0,100 [+0,082, +0,117] |
| T4c | +0,045 [+0,038, +0,052] | +0,038 [+0,032, +0,044] | +0,038 [+0,032, +0,044] |

- **El pre-entrenamiento sigue siendo lo que más aporta**, con tamaños parecidos en las tres versiones. En cada tarea aporta varias veces más que la mayor diferencia entre versiones.
- **Dos cautelas.** La referencia sin pre-entrenar es una sola semilla. Y parte con desventaja: sus embeddings arrancan al azar y quedan congelados durante el ajuste, como en v0, lo que infla el aporte en las tres columnas por igual.

## 8. Del pre-entrenamiento a las tareas

| | v0 | v1 | v1.1 |
|---|---|---|---|
| Completar el empleo (MLM), contra v0 | referencia | peor: +0,111 nats | peor todavía: +0,155 nats |
| SOP sin atajo (AUC pareada) | 0,759-0,776 | 0,725 | 0,779 |
| T1 | 0,619 | **0,628** | 0,621 |
| T3 | 0,725 | 0,732 | 0,727 |
| T4 | 0,772 | 0,778 | 0,777 |
| T2c | 0,741 | 0,743 | **0,749** |
| T2, T3d, T4c | — | empate con v0 | empate con v0 |

- **Las medidas del pre-entrenamiento no ordenan a las versiones como las tareas.** v0 es la mejor completando el empleo y es la peor, o empata, en todas las tareas. v1 tiene el peor SOP y es la mejor en T1.
- **La única conexión que se verificó** es la de T1 entre v1.1 y v1, por grupos de huecos (sección 6).
- **Consecuencia práctica:** el esfuerzo dedicado a igualar el MLM de v0 no era necesario para las tareas. No lo sabíamos antes de correr esta fase.

## 9. Qué se puede concluir

**Establecido:**

1. Escribir los meses sin registro no perjudica al transformer en ninguna de las 7 tareas, y el costo de cómputo del ajuste fino casi no cambia.
2. v1 mejora T1 respecto de v0 en +0,010 de AUL. Se repite en validación, con la etiqueta de 2021 y en todas las semillas, **y contra los tres pre-entrenamientos de v0** (+0,010, +0,012 y +0,017; fase 4b).
3. v1.1 es la mejor versión en T2c (+0,008 sobre v0, +0,007 sobre v1), en test y en validación, **y contra los tres pre-entrenamientos de v0** (+0,006 a +0,008 en test, +0,004 a +0,008 en validación; fase 4b).
5. v1.1 no reproduce la mejora de v1 en T1: queda −0,008 por debajo, y la diferencia está en las personas con hasta 50 % de huecos.
6. El transformer sigue por debajo de la logística con variables de tiempo en T1, con v0 y con v1.1. Con v1 la distancia baja a la mitad o menos.
7. El GRU no gana nada con los huecos.

**Era «probable» o «firme» antes de la fase 4b y ya no está establecido** (sección 11): la mejora de v1 en T3 (+0,008 contra v0 s0, +0,003 y +0,004 contra los otros dos, y −0,001 en validación) y en T4 (+0,006, +0,002 y +0,002; en validación −0,001 y 0,000), y la de v1.1 en T4 (+0,005, +0,001 y +0,001). Eran reales contra el pre-entrenado de v0 que usé de referencia, pero ese quedó por debajo de los otros dos.

**No establecido:**

- Que v1 alcance a la logística con tiempo en T1. Lo cumple con la regla del plan sobre test y no lo cumple en validación.
- Que v1.1 mejore T1: contra el pre-entrenado de v0 de referencia da +0,002, y contra los otros dos +0,004 y +0,009. El IC incluye el cero en dos de las tres comparaciones, en test y en validación.
- Cualquier diferencia entre versiones en T3, T4 y T3d.

**Hipótesis, sin probar:**

- **Por qué v1 gana en T1.** En v1 los `SINREG` eran objetivos del MLM: el modelo tenía que predecir dónde hay un hueco y de qué tipo. Eso se parece a la pregunta de T1 (¿esta persona deja de estar registrada?). v1.1 recibe los `SINREG` sólo como entrada. Encaja con que la ventaja de v1 sobre v1.1 esté en T1 y T3, pero no está aislado: los tres arreglos de v1.1 entraron juntos.
- **Por qué v1.1 gana en T2c.** No tengo explicación. T2c depende del salario, y v1.1 no completa mejor el salario en el MLM (+0,152 nats contra v0; v1, +0,101).
- **Por qué la ganancia aparece también en personas sin huecos.** Sus documentos son iguales a los de v0, así que tiene que venir de lo aprendido con el resto del corpus. No sé qué es.

**Límites:**

- **Una sola corrida de pre-entrenamiento de v1 y una de v1.1.** Las 3 semillas de cada versión son del ajuste fino y parten del mismo pre-entrenado. Parte de la diferencia entre versiones puede ser el azar de ese único pre-entrenamiento. La fase 4b lo midió en v0, con tres pre-entrenamientos (sección 11); en v1 y v1.1 no se pudo.
- **Las diferencias son chicas:** las que resisten al azar van de +0,006 a +0,017.
- **La validación no es una muestra virgen:** se usó para elegir la mejor época. Sirve para ver si una diferencia entre versiones se repite, que es para lo que la uso.
- **La lectura por validación y las etiquetas «firme / probable / empate» las definí después de ver los resultados.** La regla del plan era ambigua y la informo en sus dos lecturas.
- **T3d tiene 1.683 personas de test** y sus predicciones cambian mucho de una semilla a otra.
- **No se repitieron los controles de la fase 8 de v0** (sin atributos de último valor, tiempo destruido). La posible fuga por esos atributos afecta igual a las tres versiones.
- **La mejor línea de base tabular se elige mirando el test.**

## 10. Correcciones a lo que dije antes

- **En la vista previa del 2026-11-09** presenté las mejoras de v1 en T3 y T4 y las de v1.1 en T4 y T3d como significativas sin más. Con las semillas y la validación a la vista: T4 de v1 es firme, T3 de v1 y T4 de v1.1 son probables, y T3d de v1.1 no se sostiene.
- **Dije que v1 «cumple el criterio» sin matiz.** La mejora en T1 es firme; lo de alcanzar a la logística, no.
- **Dije que el GRU con huecos empata en las 7 tareas.** En T4 queda apenas abajo, también en validación.
- **Anoté el MAE y el F1 de T4 como indicio de mejora.** Son sobre todo un cambio en cuántas veces se predice «igual».
- **Tomé el pre-entrenado de v0 de la semilla 0 como «el» valor de v0.** Era una sola corrida y resultó de las más bajas en T3 y T4. Por eso presenté como mejoras de v1 y v1.1 en T3 y T4 cosas que son, en buena parte, azar del pre-entrenamiento de v0 (sección 11). La mejora de v1 en T3 y la de v1.1 en T4 las llamé «probables»; ya no.
- **En el plan sobreestimé el costo** (45-60 h contra 30,8 h) y escribí una regla de ruido de semilla ambigua.

## 11. Fase 4b: el azar del pre-entrenamiento

Plan: `plans/PLAN_v1_1_fase4b.md`. Los jobs 1186594 a 1186617 (24 corridas) corrieron el 2026-11-10 en Mendieta y terminaron todos bien, en 16 a 39 minutos cada uno.

### Qué se hizo

En v0 hay tres pre-entrenamientos de 150 épocas, con semillas 0, 1 y 2. La fase 4 usó sólo el de semilla 0. Se ajustaron en T1, T3, T4 y T2c los de semillas 1 y 2, con el mismo ajuste fino (3 semillas de ajuste cada uno). Así cada tarea tiene tres valores de v0, uno por pre-entrenamiento, para ver cuánto cambia v0 sólo por el azar del pre-entrenamiento. Las tareas son las que tenían diferencias firmes o probables en la fase 4.

### Valores (media de 3 semillas de ajuste; test, y entre paréntesis validación)

| Tarea | v0 s0 | v0 s1 | v0 s2 | v1 | v1.1 |
|---|---|---|---|---|---|
| T1 (AUL) | 0,619 (0,612) | 0,617 (0,610) | 0,611 (0,607) | **0,628** (0,622) | 0,621 (0,615) |
| T3 (AUL) | 0,725 (0,711) | 0,728 (0,716) | 0,730 (0,717) | 0,732 (0,716) | 0,727 (0,711) |
| T4 (AUC macro) | 0,772 (0,767) | 0,777 (0,772) | 0,777 (0,771) | 0,778 (0,771) | 0,777 (0,770) |
| T2c (AUC macro) | 0,741 (0,740) | 0,743 (0,744) | 0,741 (0,741) | 0,743 (0,743) | **0,749** (0,748) |

- **Los tres pre-entrenamientos de v0 difieren entre sí hasta 0,007** (T1 test; entre 0,002 y 0,006 en las otras). Es del mismo orden que las diferencias de la fase 4.
- **El pre-entrenado de v0 que usé como referencia (semilla 0) quedó por debajo de los otros dos en T3 y T4** (0,004 a 0,006 en las dos muestras, con el IC fuera del cero en siete de las ocho comparaciones), y fue el más alto en T1.

### Criterio fijado en el plan

«La versión con huecos supera el azar del pre-entrenamiento si queda por encima de los tres valores de v0, en test y en validación.»

| Tarea | Versión | Sobre los 3 v0 (test / validación) | Menor margen (test / validación) | Veredicto del plan |
|---|---|---|---|---|
| T1 | v1 | sí / sí | +0,010 / +0,010 | supera el azar |
| T1 | v1.1 | sí / sí | +0,002 / +0,003 | supera el azar, por la letra; ver abajo |
| T3 | v1 | sí / no | +0,003 / −0,001 | no se distingue |
| T3 | v1.1 | no / no | −0,003 / −0,006 | no se distingue |
| T4 | v1 | sí / no | +0,002 / −0,001 | no se distingue |
| T4 | v1.1 | sí / no | +0,001 / −0,003 | no se distingue |
| T2c | v1 | no / no | −0,000 / −0,001 | no se distingue |
| T2c | v1.1 | sí / sí | +0,006 / +0,004 | **supera el azar** |

**Una salvedad sobre mi propio criterio.** Tal como lo escribí, sólo pide que la media de la versión quede por encima, sin importar por cuánto. Con eso, v1.1 en T1 «supera» por +0,002, un margen menor que lo que varían los v0 entre sí (0,007): no lo tomo como superación. Con el criterio más exigente (margen mayor que el rango de los v0 y diferencia pareada con el intervalo fuera del cero contra los tres), pasan sólo **v1 en T1** y **v1.1 en T2c**. Informo las dos lecturas; la segunda es la que uso en las conclusiones.

### Diferencias pareadas [IC 95 %] de las que dependen las conclusiones

| Tarea | Comparación | Test | Validación |
|---|---|---|---|
| T1 | v1 − v0 s0 / s1 / s2 | +0,010 * / +0,012 * / +0,017 * | +0,010 * / +0,012 * / +0,014 * |
| T1 | v1.1 − v0 s0 / s1 / s2 | +0,002 / +0,004 / +0,009 * | +0,003 / +0,005 / +0,008 * |
| T3 | v1 − v0 s0 / s1 / s2 | +0,008 * / +0,004 / +0,003 | +0,005 * / −0,001 / −0,001 |
| T4 | v1 − v0 s0 / s1 / s2 | +0,006 * / +0,002 / +0,002 | +0,004 * / −0,001 / +0,000 |
| T4 | v1.1 − v0 s0 / s1 / s2 | +0,005 * / +0,001 / +0,001 | +0,003 / −0,003 / −0,001 |
| T2c | v1.1 − v0 s0 / s1 / s2 | +0,008 * / +0,006 * / +0,008 * | +0,008 * / +0,004 * / +0,006 * |

`*` = el IC excluye el cero. Todas las diferencias entre los tres pre-entrenamientos de v0 y los intervalos completos están en `fase4/fase4b.md`.

### Qué cambia

- **T1, v1: se confirma.** Mejora contra los tres v0 en test y en validación, con diferencias de +0,010 a +0,017, y el margen mínimo supera el rango de los v0. Con el promedio de los tres v0 como referencia (0,6155 en test) v1 queda +0,013 arriba.
- **T2c, v1.1: se confirma.** Con el promedio de los tres v0 (0,7417), +0,0075. v1 no mejora T2c contra ninguno.
- **T3 y T4: no se sostiene.** Contra el promedio de los tres v0 las ventajas de v1 bajan a +0,005 (T3) y +0,003 (T4) en test, y a +0,001 en validación; las de v1.1 en T4, a +0,002 y −0,000. Las diferencias que veía la fase 4 venían sobre todo de que el v0 de referencia estaba bajo.
- **T1, v1.1: no se confirma.** Sigue siendo un empate, con la pequeña ventaja nominal de +0,002 a +0,009 según el v0.
- **El criterio de éxito de `PLAN_v1.md` queda igual que en la sección 5.** Se apoya en T1, y la mejora de v1 en T1 resiste. En T3 y T4 «no empeoran» sigue valiendo. La salvedad sobre alcanzar a la logística no cambia: v1 sigue a −0,006 de ella (0,634). Los v0 de semillas 1 y 2 quedan a −0,017 y −0,023, así que, medido contra los tres v0, v1 recorta más de la distancia que lo dicho en la sección 5.

### Límites

- **Dos pre-entrenamientos más de v0 no son una distribución.** Dan una idea del tamaño del azar (rango de 0,002 a 0,007), no su cola. Un cuarto pre-entrenamiento podría salir por arriba de v1 en T1; lo que se sabe es que tres no lo hicieron.
- **El azar de v1 y de v1.1 no se midió.** Si fuera mayor que el de v0, hasta las diferencias confirmadas podrían ser de esa corrida. No hay motivo para pensarlo, pero no está probado.
- **La comparación se hizo en 4 de las 7 tareas.** T2, T3d y T4c ya empataban y no se repitieron.
- **El criterio fijado era laxo** (sólo ordena las medias); la lectura exigente la agregué yo después de ver los resultados.

## 12. Qué sigue (para decidir)

Nada de esto está decidido ni encolado. Cada opción necesita su plan y aprobación. La opción 1 de la versión anterior de este informe ya está hecha (sección 11).

1. **Otra semilla de pre-entrenamiento de v1** (~5,5 h de GPU, más su ajuste fino en T1). Es la prueba directa de que la mejora de T1 es de la versión y no de esa corrida. Ahora es más barata de justificar: es la única tarea donde v1 resistió, así que alcanza con T1 (3 corridas de ajuste).
2. **Aislar los arreglos de v1.1.** Un pre-entrenamiento con el SOP sin atajo y con los `SINREG` como objetivos del MLM (~5,5 h). Prueba la hipótesis de por qué v1 gana en T1 y podría juntar lo mejor de las dos versiones. Tiene sentido ahora que se sabe que la ventaja de v1 en T1 es real y la de v1.1 en T2c también.
3. **Seguir con `PLAN_v1.md`:** control con un solo token `SINREG` (fase 5) y análisis de qué aprendió el modelo sobre los huecos (fase 6), con v1 como modelo principal.
4. **Indicador de campo dentro del evento** (`v1/informes/fase3_evaluacion.md`, D5). Sigue pendiente y afecta a las tres versiones. A la luz de la sección 8, su efecto sobre las tareas es incierto.

**Recomendación:** la 2. Con la fase 4b hay dos efectos reales y distintos (v1 en T1, v1.1 en T2c) y una hipótesis concreta sobre el primero; la 2 la pone a prueba y a la vez dice si se pueden tener los dos efectos con un solo pre-entrenamiento. La 1 es más barata pero sólo confirma lo que ya resistió contra tres pre-entrenamientos de v0.

## Cómo reproducir

Desde `v1_1/`, con las predicciones de las 64 corridas en `runs/` y `runs/v1pre/` y las de v0 en `../v0/runs/`:

```bash
PYTHONPATH=src ../v0/.venv/bin/python scripts/comparar_versiones.py --bootstrap 1000   # ~35 min: fase4/<tarea>.md y resumen.json
PYTHONPATH=src ../v0/.venv/bin/python scripts/fase4_detalle.py --bootstrap 1000        # ~6 min con 4 procesos: detalle.json y corridas.md
PYTHONPATH=src:scripts ../v0/.venv/bin/python scripts/fase4b_comparar.py --bootstrap 1000   # ~12 min con 4 procesos: fase4b.json y fase4b.md (necesita v0/runs/pre_s1 y pre_s2)
```

- Las tablas `fase4/<tarea>.md` son la salida de la corrida del 2026-11-09 de `comparar_versiones.py`, restaurada desde su registro. Las predicciones y el script no cambiaron desde entonces, y sus semillas aleatorias son fijas. `resumen.json` no se volvió a generar: lo que traía está en `detalle.json`.
- Los intervalos de `detalle.json` usan otra secuencia aleatoria. Las diferencias coinciden con las de las tablas; algún extremo puede cambiar en la tercera cifra.
