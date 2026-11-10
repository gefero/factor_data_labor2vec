# v1.1: pre-entrenamiento de 150 épocas y prueba de la dilución

Generado el 2026-11-09. Plan: `plans/PLAN_v1_1.md` (pasos 5 y 6). Antecedente: `v1/informes/fase3_evaluacion.md`, sección 6.

## Resumen

- **La hipótesis de la dilución queda descartada.** Con los `SINREG` fuera de los objetivos del MLM y el SOP sin atajo, v1.1 predice el empleo **peor** que v0: **+0,155 nats [+0,152, +0,157]** sobre los mismos 462.590 casos. La banda de semilla de v0 es +0,009 a +0,017, y v1 daba +0,111. El criterio fijado en el plan pedía ≤ 0,03 para confirmarla.
- **El resultado cae más allá del caso «descartada» del plan**, que suponía ~0,11: v1.1 también queda +0,044 por encima de v1.
- **Lo que queda como sospechoso principal es la presencia de los `SINREG` en la entrada.** v0 y v1.1 tienen los mismos objetivos; lo que los separa es esa entrada y el SOP adaptado a ella. La corrida no permite separar esas dos cosas ni identifica el mecanismo.
- **La brecha se abre en un momento preciso del entrenamiento**, entre los pasos 15.000 y 25.000, y después queda fija en ~0,155.
- **El déficit está concentrado en reconocer qué variable falta en el mes:** +0,26 con un solo token tapado y +0,10 con tres o más.
- **El SOP sin atajo funciona:** AUC pareada 0,779, a la par de v0 (0,759-0,776) y por encima de v1 sobre las mismas alteraciones (0,725).
- **Nada de esto dice todavía si v1.1 es peor en las tareas.** Eso lo decide la fase 4.

## 1. El entrenamiento

Corrida `runs/pre_150ep`, semilla 0, mismo calendario que v0 y v1. Siete tramos `short` encadenados (jobs 1185609 a 1185615), todos COMPLETED y todos en el nodo `ivb04`. Los seis primeros suman unas 5 h 30 min y llegan al último paso (56.249); el séptimo sólo restauró el checkpoint y terminó (2 min). Sin NaN. El modelo es el del último paso.

| Validación final | v0 | v1.1 | v1 |
|---|---|---|---|
| Perplejidad del MLM | 4,73 | 5,52 | 3,95 (no comparable) |
| Perplejidad unigrama | 81,4 | 82,1 | 59,7 |
| Pérdida del MLM | 1,553 | 1,709 | 1,374 (no comparable) |
| Pérdida del MLM, sólo empleo | — | 1,712 | — |
| Pérdida del MLM, sólo fondo | — | 1,104 | — |
| Acierto del MLM | 47,8 % | 44,8 % | 55,3 % (no comparable) |
| AUC del SOP | 0,865 | 0,873 | 0,913 (con atajo) |
| Recall del SOP: normal / invertido / mezclado | 0,91 / 0,39 / 0,63 | 0,91 / 0,50 / 0,62 | 0,95 / 0,57 / 0,67 |

Las cifras de v1 no se comparan porque incluyen objetivos `SINREG` casi gratis. Las de v1.1 sí son comparables con las de v0: el unigrama prácticamente coincide.

### Cuándo se abre la brecha

Pérdida del MLM en validación (v0 en sus tres semillas, sobre el mismo calendario):

| Paso | v0 s0 | v0 s1 | v0 s2 | v1.1 | v1.1 − v0 s0 |
|---|---|---|---|---|---|
| 5.624 | 2,031 | 2,137 | 2,025 | 2,022 | −0,009 |
| 10.124 | 1,937 | 1,972 | 1,984 | 1,934 | −0,003 |
| 14.624 | 1,894 | 1,936 | 1,945 | 1,874 | −0,019 |
| 17.999 | 1,798 | 1,842 | 1,941 | 1,854 | +0,056 |
| 20.249 | 1,723 | 1,852 | 1,833 | 1,872 | +0,149 |
| 24.749 | 1,678 | 1,744 | 1,713 | 1,833 | +0,155 |
| 29.249 | 1,652 | 1,693 | 1,681 | 1,816 | +0,164 |
| 39.374 | 1,599 | 1,610 | 1,604 | 1,758 | +0,159 |
| 49.499 | 1,556 | 1,586 | 1,580 | 1,718 | +0,162 |
| 56.249 | 1,553 | 1,580 | 1,576 | 1,709 | +0,156 |

Hasta el paso ~15.000, v1.1 va igual o algo mejor que v0. Después, las tres semillas de v0 hacen una bajada fuerte (de ~1,90 a ~1,70, entre los pasos 16.000 y 27.000 según la semilla) y v1.1 no: baja de 1,88 a 1,83. Desde el paso ~25.000 las curvas avanzan en paralelo, con ~0,155 de diferencia, hasta que la tasa de aprendizaje se agota. **No parece un aprendizaje más lento que se iba a alcanzar al final: v0 aprende algo en esa etapa que v1.1 no aprende.** Con este calendario no se puede saber si lo aprendería con más pasos.

## 2. La prueba: los mismos casos

`scripts/diagnostico_pre.py`, en CPU local, 2026-11-09 de 12:00 a 12:49 hora de Argentina. Mismo diseño que la sección 6 de la evaluación de v1: 3.696 trabajadores de validación, los mismos casos tapados en los tres modelos, sin alteración del SOP en el MLM, intervalos del 95 % con 2.000 remuestreos de trabajadores. Salidas en `runs/diagnostico_pre/` (ignoradas por git).

**Verificaciones.** Los casos y los documentos son idénticos a los de la evaluación de v1; sólo cambian las alteraciones del SOP de v1, como corresponde. El modelo de v1, vuelto a pasar, reproduce la corrida anterior con diferencia 0 en todos los casos. Las alteraciones del SOP de v1.1 tienen 0 casos con atajo y 0 invisibles.

### Resultado principal

| Variable | NLL v0 (s0) | v1.1 − v0 [IC 95 %] | v1 − v0 | Semilla 1 − 0 | Semilla 2 − 0 |
|---|---|---|---|---|---|
| salario | 3,718 | +0,152 [+0,147, +0,157] | +0,101 | +0,018 | +0,015 |
| tamaño | 1,017 | +0,171 [+0,167, +0,174] | +0,120 | +0,006 | +0,007 |
| rama | 1,026 | +0,136 [+0,131, +0,142] | +0,114 | +0,014 | +0,044 |
| provincia | 0,988 | +0,142 [+0,138, +0,146] | +0,096 | −0,005 | +0,005 |
| inicio de la empresa | 0,947 | +0,173 [+0,169, +0,176] | +0,123 | +0,013 | +0,014 |
| sexo | 0,661 | +0,016 [+0,003, +0,030] | +0,026 | +0,015 | +0,009 |
| año de nacimiento | 1,342 | +0,199 [+0,171, +0,229] | +0,524 | +0,063 | +0,037 |
| **empleo (todas las variables)** | **1,539** | **+0,155 [+0,152, +0,157]**; peor en el 83 % | **+0,111** | **+0,009** | **+0,017** |
| documentos idénticos (463 personas sin huecos) | 1,500 | +0,168 [+0,161, +0,174]; peor en el 94 % | +0,104 | +0,009 | +0,017 |

**Aplicación del criterio del plan:** queda en el caso 3, dilución descartada. Es nueve veces la semilla 2 de v0, y el intervalo no llega a tocar el valor de v1.

### Según los huecos de la persona

| Fracción de meses sin registro | Trabajadores | v1.1 − v0 | v1 − v0 | v1.1 − v1 |
|---|---|---|---|---|
| ninguno | 460 | +0,171 | +0,108 | +0,064 |
| hasta 10 % | 299 | +0,177 | +0,107 | +0,069 |
| 10-30 % | 452 | +0,168 | +0,110 | +0,058 |
| 30-50 % | 436 | +0,156 | +0,113 | +0,042 |
| 50-70 % | 483 | +0,132 | +0,110 | +0,021 |
| 70-100 % | 1.566 | +0,082 | +0,121 | **−0,039** |

A diferencia de v1, que era parejo, en v1.1 **el déficit es mayor cuanto menos huecos tiene la persona**. Las personas sin huecos reciben exactamente el mismo documento que en v0, y son de las que más pierden. O sea que el problema no está en procesar esa entrada: está en los pesos que el modelo aprendió con todo el corpus.

### Según la posición en la trayectoria

| Posición del mes | Casos | v1.1 − v0 | v1 − v0 | v1.1 − v1 |
|---|---|---|---|---|
| dentro de un tramo de empleo | 437.836 | +0,155 | +0,108 | +0,047 |
| primer mes de la historia | 6.681 | +0,085 | +0,103 | −0,018 |
| nueva relación sin hueco previo | 6.248 | +0,159 | +0,129 | +0,030 |
| primer mes después de un hueco | 11.825 | +0,173 | **+0,212** | **−0,039** |

El exceso de v1 tras un hueco (0,10 por encima de su nivel general) **casi desaparece** en v1.1 (0,02, similar a lo que varía ese estrato entre semillas de v0). Los documentos son los mismos en v1 y v1.1, así que la distancia entre un empleo y el anterior no explicaba ese exceso. Era el único dato a favor de la hipótesis de la ventana local, que queda sin apoyo.

### Reconocer qué variable falta

| Tokens tapados en el mismo mes | Casos | v1.1 − v0 | v1 − v0 | Predice otra variable: v0 | v1.1 | v1 |
|---|---|---|---|---|---|---|
| 1 (deducible por descarte) | 77.518 | **+0,260** | +0,192 | 0,261 | **0,362** | 0,344 |
| 2 | 175.546 | +0,171 | +0,122 | 0,477 | 0,513 | 0,506 |
| 3 o más | 209.526 | +0,102 | +0,072 | 0,607 | 0,621 | 0,617 |

El déficit se concentra donde la variable se puede deducir mirando el resto del mes, igual que en v1 y más marcado. La regla de copiar al vecino sigue muy por encima de todos los modelos (0,94-0,98 fuera del salario; en v1.1, 0,49-0,61).

### SOP

AUC pareada: el alterado contra el normal de la misma persona, 3.513 alterados en v1 y v1.1, sin atajo.

| | v0 s0 | v0 s1 | v0 s2 | v1.1 | v1 (mismas alteraciones que v1.1) |
|---|---|---|---|---|---|
| Comparable («resto») | 0,759 | 0,770 | 0,776 | **0,779** [0,766, 0,793] | **0,725** [0,710, 0,739] |

- v1.1 queda en el borde superior de v0, sin diferencia clara con las semillas 1 y 2.
- Frente a v1, sobre los mismos documentos, la ventaja es clara: lo que v1 aprendió fue en buena parte el atajo.
- El 0,725 de v1 es más bajo que el 0,782 de su «resto» en la evaluación anterior porque las alteraciones son otras. Sólo se compara dentro de esta tabla.
- El plan no fija umbral: el SOP es una tarea auxiliar.

## 3. Qué se puede concluir

**Establecido:**

1. Los `SINREG` como objetivos no eran la causa del déficit, ni el atajo del SOP. Sacarlos no sólo no recupera el nivel de v0: lo empeora.
2. v0 y v1.1 tienen los mismos objetivos del MLM, y aun así difieren en 0,155. Esa diferencia tiene que venir de lo que queda distinto: los `SINREG` en la entrada (con documentos 1,4 veces más largos en promedio) o el SOP adaptado a ellos.
3. Ocurre en una etapa concreta del entrenamiento y afecta sobre todo a personas con pocos huecos y a la tarea de reconocer la variable que falta.
4. v1.1 no es peor que v1 en todo: es mejor en personas con muchos huecos (−0,039), tras un hueco (−0,039) y en año de nacimiento (1,866 → 1,541), y mejor en el SOP. Es peor en el resto, que es la mayoría de los casos de empleo.

**Hipótesis, sin probar:**

- **Tener dos tipos de bloque le cuesta a la estructura que el modelo necesita.** En v0 todo documento es una sucesión regular de bloques de 6 tokens. Quizás v0 aprende en esa etapa a deducir qué variable falta aprovechando esa regularidad, y los bloques de 2 tokens lo estorban. Encaja con el momento de la brecha y con dónde se concentra, pero no está medido.
- **Capacidad.** El mismo modelo de 8,1 M de parámetros también tiene que representar los huecos. No se puede descartar ni confirmar.

**Sin explicación por ahora:** por qué v1.1 queda peor que v1 en personas con pocos huecos. Sus documentos sin huecos son iguales y v1.1 dedica más objetivos al empleo; se esperaría lo contrario.

**Límites de esta prueba:**

- v1.1 tiene una sola semilla. La banda de ruido se midió en v0 (+0,009 a +0,017, con la validación del entrenamiento hasta +0,027). El +0,155 está muy por encima; el +0,044 contra v1 también, pero con menos margen.
- Los arreglos de v1.1 entraron juntos. El plan decidió no aislar cada uno, así que no se puede repartir el efecto.
- Mide el MLM, que es una tarea auxiliar. **Un MLM peor no implica peores T1 a T4.**

**Corrección de mi evaluación anterior:** en `v1/informes/fase3_evaluacion.md` escribí que la dilución era la hipótesis que mejor encajaba. Era una hipótesis razonable y por eso se fijó el criterio antes de entrenar, pero resultó equivocada.

## 4. Qué sigue (para decidir)

El plan pasaba v1.1 a la fase 4 sólo si se confirmaba la dilución. No se confirmó, así que la decisión queda abierta:

1. **Fase 4 con v1.1** (ajuste fino de T1 a T4, tres semillas, GRU). Es la prueba que responde la pregunta original de v1: si ver los huecos mejora las tareas. v1.1 tiene un SOP limpio y es mejor que v1 sobre los documentos sin atajo. **Aviso:** el déficit es mayor en personas con pocos huecos, y la cohorte de T1 tiene pocos (17 % de los meses). Si el déficit del MLM importa en las tareas, ahí debería notarse.
2. **Fase 4 con v1**, o con los dos. v1 predice mejor el empleo en esa misma población, aunque aprendió el SOP con atajo. Con los dos el costo se duplica.
3. **Indicador de campo dentro del evento** (sección 6, D5, de la evaluación): ataca directamente donde está concentrado el déficit, y además un problema que tienen todas las versiones. Es un cambio de diseño que obliga a re-entrenar también v0 y se aparta de life2vec.
4. **Averiguar la causa:** otra semilla de v1.1, o una corrida con cada arreglo por separado. Son ~5,5 h de GPU por corrida. Sólo vale la pena si la fase 4 muestra que el déficit importa.

**Recomendación: la opción 1.** El MLM ya dio lo que podía dar, y seguir afinándolo sin saber si afecta a las tareas es optimizar a ciegas. Si T1 a T4 empeoran respecto de v0, recién ahí conviene pasar a la 3 o a la 4.
