# labor2vec v0: resumen de resultados con la estructura del informe de life2vec

Escrito el 2026-12-02. Sigue el orden de la sección de resultados de Savcisens et al. (2023, arXiv 2306.03009v1, copia en `data/docs/2306.03009v1.pdf`): 2.1 eventos y secuencias, 2.2 el modelo, 2.3 predicción, 2.4 espacio de conceptos, 2.5 resúmenes de personas, y después la discusión. En cada sección va primero **qué dice el paper** y después **qué da v0**, con un veredicto: *se replica*, *se replica a medias*, *no se replica* o *no comparable*. La sección 2.6 junta las pruebas que el paper no hace y que cambian la lectura de v0.

Todas las cifras salen de informes ya escritos (fuentes al final). Nada se recalculó para este resumen. Convenciones: test salvo que se diga otra cosa; media de 3 semillas de ajuste fino cuando corresponde; IC 95 % bootstrap de 1.000 réplicas; `*` = el IC pareado excluye el cero. Los valores con el paper **no se comparan**: otros datos y otras tareas; sólo sirve el orden entre modelos y el patrón.

---

## Resumen

**Paper.** Con registros daneses de trabajo y salud de 6 millones de personas (2008-2015), life2vec predice la mortalidad a 4 años «superando al estado del arte por ~11 %», predice matices de personalidad, aprende un espacio de conceptos ordenado y robusto, y produce resúmenes de personas organizados como un continuo del riesgo, interpretables con TCAV.

**v0.** Con la MLER argentina (empleo asalariado registrado privado, muestra del 3 %, mes a mes, 1996-2021; 575.642 personas), el mismo modelo:

- **Pre-entrena de forma estable** (perplejidad 4,73 contra 81,4 de una referencia de frecuencias; variación entre 3 semillas 1,5 %).
- **Aprende un espacio de conceptos con estructura económica real y reproducible**: los 100 percentiles salariales en una curva ordenada (como en el paper), ramas y provincias agrupadas por sector y región más que el azar. A diferencia del paper, aparecen *hubs*.
- **En predicción, no replica la ventaja del paper en la tarea análoga a la mortalidad** (salida del empleo registrado, T1: empate con la logística, el GRU y la FFNN). **Sí la replica en las tareas de movilidad entre empresas** (cambio de rama T3 y de tamaño T4), con una ventaja relativa sobre el GRU y la FFNN del mismo orden que la del paper.
- **El espacio de personas no se organiza por el resultado** (como en el paper) sino por quiénes son las personas (salario, rama, tamaño). **El TCAV quedó degenerado.**
- **Controles que el paper no hace** achican la ventaja: con líneas de base que reciben 20 variables de tiempo hechas a mano, la logística supera al transformer en T1, empata en T3 y sólo en T4 (y en dos variantes) queda una ventaja consistente, de 0,01 a 0,03.

![Figura 1](figuras/resumen_veredictos.png)

**Figura 1.** Resumen visual: cada sección de resultados del paper, lo que encuentra v0 y si se replica. Ícono y texto llevan el veredicto; el color sólo lo acompaña.

---

## 1. Planteo

El paper pregunta si un modelo de lenguaje sobre secuencias de eventos de vida puede predecir resultados individuales con datos muy ricos. v0 pregunta qué pasa con un registro más típico: **una sola fuente, resolución mensual, pocos atributos por evento**, de un país de ingreso medio. La tarea principal de ajuste fino (T1) ocupa el lugar de la mortalidad.

---

## 2. Resultados

### 2.1 Eventos y secuencias de vida

**Paper.** Cada registro (ingreso, empleo, diagnóstico) es un evento escrito como una «oración» de tokens sintéticos, con dos marcas de tiempo (edad y días desde el 1-1-2008) y un indicador de segmento. Datos: 6 millones de residentes, registros diarios, decenas de tipos de evento y vocabulario de miles de tokens (704 diagnósticos, ocupaciones ISCO-08, ramas DB07, municipios, ingreso en 100 percentiles, etc.).

**v0.** Misma idea, con lo que trae la MLER:

| | Paper | v0 |
|---|---|---|
| Fuente | Cuentas del mercado laboral + registro de pacientes (Dinamarca) | MLER (MTEySS): una fila por trabajador, relación laboral y mes |
| Período | 2008-2015 (8 años) | 1996-2015 visible al modelo (20 años); etiquetas en 2019 y 2021 |
| Personas | 6 millones (3,25 M filtradas) | 575.642 (sin sexo o año de nacimiento excluidos); pre-entrenamiento con 344.025 |
| Resolución | diaria | mensual |
| Atributos por evento | hasta 16 en trabajo + diagnóstico, tipo de paciente, urgencia | 5: percentil salarial del mes, tamaño (4 tramos), rama (4 dígitos), provincia, antigüedad de la empresa (4 tramos) |
| Vocabulario | miles de tokens | 519 tokens |
| Largo del documento | — | mediana 268 tokens; p99 1.456; 0,12 % supera 2.560 y se trunca |

- **Validación de los datos:** se reproducen exactamente los cuadros oficiales de empleo de la muestra (total mensual, sexo, sector, provincia y rama a 4 dígitos; una sola discrepancia de 2 casos) y los percentiles salariales oficiales con error < 0,01 %. El paper no informa una validación así.
- **El salario es percentil dentro de cada mes** (calculado con entrenamiento), lo que neutraliza la inflación sin depender de un índice de precios.
- **Tres limitaciones propias de la fuente** que el paper no tiene: (i) rama, provincia y antigüedad de la empresa son de **«último valor»** (toda la relación lleva el último dato registrado; posible fuga de información posterior al corte); (ii) desaparecer de la muestra mezcla desempleo, informalidad, empleo público, cuentapropismo, jubilación, emigración y muerte; (iii) el año de nacimiento se borra para quienes superaron los 85 años.

**Veredicto:** *adaptación fiel del esquema, con datos mucho más pobres.* Diferencias con el código original verificadas: orden de tokens dentro del evento fijo (aleatorio en el original), ruido temporal ±15 días (±5) y eliminación del 10 % de los tokens por documento (un token por evento).

![Figura 2](figuras/esquema_labor2vec_flujo.png)

**Figura 2.** De la historia laboral a la predicción, con un trabajador inventado. **1)** Sus relaciones registradas en la MLER, con el hueco sin registro, el corte (31-12-2015) y el período que se predice. **2)** Cada mes de cada relación es un evento: cinco tokens (salario, tamaño, rama, provincia e inicio de la empresa) más `[SEP]`. **3)** A cada token se le suman su edad, su posición absoluta (días desde el 1-1-1996) y su segmento. **4)** El documento que recibe el modelo: el fondo y los 131 eventos en orden, 790 tokens (entero en el anexo). **5)** El transformer, pre-entrenado con MLM y SOP, resume el documento en un vector por persona, y un decodificador por tarea predice T1 a T4. El documento se arma con el mismo código que el del modelo.

### 2.2 El modelo labor2vec

**Paper.** Encoder Performer tipo BERT, pre-entrenado con enmascarado de tokens (MLM) y predicción del orden de la secuencia (SOP); después, ajuste fino por tarea. El paper elige la configuración por una «perplejidad total» que mezcla MLM y SOP (1,83 a 2,04, Tabla A5); no informa perplejidad del MLM sola, AUC del SOP, una línea de base ni variación entre semillas.

**v0.** Misma arquitectura sin cambios: 5 capas Performer con ReZero, dimensión 280, 10 cabezas (7 locales, 3 globales), **8,1 millones de parámetros**. MLM al 30 % + SOP de 3 clases, 150 épocas de 375 pasos (~5 h en una A30 de Mendieta).

| Modelo (validación) | Perplejidad MLM | Exactitud MLM | AUC SOP |
|---|---|---|---|
| Frecuencias de tokens (referencia) | 81,4 | | |
| 30 épocas, semilla 0 | 6,36 | 43,2 % | 0,795 |
| 150 épocas, semillas 0 / 1 / 2 | 4,73 / 4,86 / 4,84 | 47,8 / 47,5 / 47,5 % | 0,865 / 0,878 / 0,866 |

- Perplejidad **17 veces menor** que la de la referencia; 150 épocas la bajan 26 % respecto de 30, sin sobreajuste.
- Variación entre las 3 semillas: 1,5 % en perplejidad.

**Veredicto:** *no comparable en números* (el paper no informa estas medidas). El pre-entrenamiento funciona y es estable.

### 2.3 Predicciones

#### Tareas

| Tarea v0 | Pregunta | n test | Prevalencia | Métrica | Análogo en el paper |
|---|---|---|---|---|---|
| **T1** | ¿Sale del empleo registrado (ningún mes en 2019)? | 18.337 | 16,5 % | AUL | **Mortalidad a 4 años** (tarea principal) |
| **T2** | Quintil salarial en 2019 | 15.250 | 20 % por clase | QWK | **Matices de personalidad** (ordinal, QWK) |
| **T3** | ¿Cambia la rama (sector) 2015 → 2019? | 15.316 | 11,3 % | AUL | Tareas extra (emigración, SI) |
| **T4** | Tamaño de empresa en 2019 vs. 2015 (menor / igual / mayor) | 15.317 | 9,8 / 81,0 / 9,3 % | AUC macro | Tareas extra |
| T2c, T3d, T4c | Variantes: dirección del cambio salarial; sector de destino; ¿cambia el tamaño? | 15.250 / 1.683 / 15.317 | | AUC macro / AUC macro / AUL | — |

Cohorte: 25 a 55 años al 31-12-2015 con los 12 meses de 2015 registrados (el paper usa 35-55 para mortalidad). Corte de la información: diciembre de 2015 (el paper: 1-1-2016). Líneas de base iguales a las del paper (mayoría, azar, tabla de vida, logística y FFNN sobre conteos de tokens, GRU con la misma entrada), más dos propias: persistencia y logística con el estado actual.

![Figura 3](figuras/fig3_prediccion.png)

**Figura 3.** Rendimiento en test de todos los modelos en las cuatro tareas (réplica de la Fig. 2A del paper, una tarea por panel). Puntos: media de 3 semillas cuando corresponde; barras: IC 95 % no pareado. Línea azul: transformer pre-entrenado; círculo vacío: transformer sin pre-entrenar (en T2, corrida que no convergió).

#### 2.3.1 Salida del empleo registrado (el análogo de la mortalidad)

**Paper.** C-MCC 0,413 [0,40; 0,42] contra 0,369 del RNN, 0,340 de la FFNN y 0,149 de la logística: la ventaja «del 11 %» (relativa). En AUL la diferencia absoluta es menor: 0,845 contra 0,834 (RNN) y 0,822 (FFNN); la logística queda 0,11 abajo.

**v0.**

| Modelo | AUL | AUC | PR-AUC | C-MCC |
|---|---|---|---|---|
| **Transformer pre-entrenado** | **0,619** [0,610; 0,627] | 0,642 | 0,257 | 0,143 [0,131; 0,156] |
| Regresión logística | 0,617 [0,608; 0,626] | 0,640 | 0,258 | 0,159 [0,144; 0,174] |
| GRU | 0,616 [0,606; 0,625] | 0,638 | 0,259 | 0,146 |
| FFNN | 0,608 [0,600; 0,617] | 0,630 | 0,253 | 0,147 |
| Transformer sin pre-entrenar | 0,563 [0,553; 0,573] | 0,575 | 0,221 | 0,091 |
| Tabla de vida (edad y sexo) | 0,538 [0,527; 0,547] | 0,545 | 0,192 | 0,056 |
| Azar / mayoría | 0,499 / 0,500 | 0,50 | 0,165 | ≈ 0 |

- **Empate.** Diferencia pareada con la logística: +0,002 [−0,005; +0,009]. En C-MCC el transformer queda incluso 2 % a 10 % por debajo (GRU −2 %, FFNN −3 %, logística −10 %). La señal es débil para todos (AUC máximo 0,64).
- **Con la etiqueta de 2021, sin reentrenar** (6 años, incluye la pandemia; 22,8 % sale): el orden se mantiene (0,613 contra 0,609 GRU y 0,607 logística).
- **Subgrupos** (el paper, Fig. 2B-D, mira largo de secuencia, número de eventos de salud y grupos cruzados de edad y sexo, y rinde mejor en mujeres y jóvenes). v0 sólo tiene sexo y edad por separado: mujeres 0,611, varones 0,620; 25-34 0,612, 35-44 0,633, 45-55 0,611. Rendimiento parejo. En 45-55 los modelos de conteos caen (logística 0,592, FFNN 0,581) y el transformer y el GRU no; es un grupo chico (4.552), una pista.
- **Calibración:** Brier 0,133-0,137 contra 0,1376 de predecir siempre la prevalencia; el transformer sobrestima el riesgo en el tramo alto (predice ~0,39 donde se observa ~0,30).

**Veredicto:** *no se replica.* El paper encuentra una ventaja clara del transformer y una logística muy débil; en v0 los cuatro modelos empatan y la logística está pegada al transformer.

#### 2.3.2 Quintil salarial (el análogo de la personalidad)

**Paper.** Predice cuatro ítems de extraversión (ordinales, QWK). life2vec supera al RNN en los cuatro, pero la diferencia sólo es significativa en dos; el paper concluye que «buena parte de lo que hace versátil a life2vec es el dataset mismo».

**v0.**

| Modelo | QWK | MAE (quintiles) | AUC macro |
|---|---|---|---|
| **Transformer pre-entrenado** | **0,830** [0,824; 0,837] | 0,439 | 0,890 |
| GRU | 0,828 [0,821; 0,835] | 0,437 | 0,887 |
| Persistencia (repetir el quintil de 2015) | 0,822 [0,816; 0,829] | 0,465 | 0,769 |
| FFNN | 0,765 | 0,567 | 0,849 |
| Regresión logística | 0,758 | 0,566 | 0,853 |
| Transformer sin pre-entrenar | 0,745ᵃ | 0,629 | 0,822 |
| Tabla de vida / azar | 0,136 / −0,018 | | |

ᵃ Corrida que no convergió en 35 épocas (ver 2.6).

- **Transformer y GRU empatan**, y superan apenas a repetir el quintil de 2015. La diferencia está entre quienes cambian de quintil (37 % del test): QWK 0,480 contra 0,396 de la persistencia; error medio 1,03 contra 1,26 quintiles.
- Subgrupos: mujeres 0,824, varones 0,828; por edad 0,798 / 0,839 / 0,858.

**Veredicto:** *se replica el patrón del paper para personalidad* (el RNN extrae casi la misma señal que el transformer). Pero acá además una regla trivial (persistencia) llega casi al mismo valor.

#### 2.3.3 Tareas adicionales: movilidad entre empresas

**Paper.** En el SI agrega tareas de emigración para mostrar versatilidad.

**v0.** Es donde el transformer gana con claridad:

| Modelo | T3 cambio de rama (AUL) | T4 tamaño (AUC macro) |
|---|---|---|
| **Transformer pre-entrenado** | **0,725** [0,715; 0,736] | **0,772** [0,767; 0,779] |
| GRU | 0,702 [0,691; 0,713] | 0,746 [0,740; 0,752] |
| FFNN | 0,687 | 0,692 |
| Regresión logística | 0,685 | 0,691 |
| Logística con estado actual | 0,656 | 0,684 |
| Transformer sin pre-entrenar | 0,639 | 0,686 |
| Tabla de vida | 0,615 | 0,580 |

- Los intervalos no se tocan con los de ningún comparador: T3 +0,023 sobre el GRU y +0,040 sobre la logística; T4 +0,026 y +0,081.
- **En C-MCC, T3 reproduce la magnitud relativa del paper:** el transformer supera al GRU en 17 % y a la FFNN en 36 %, contra 12 % y 21 % en mortalidad.
- **Variantes:** gana en T2c (dirección del cambio salarial: 0,741 contra 0,707 GRU y 0,664 logística) y en T4c (¿cambia el tamaño?: 0,702 contra 0,682 y 0,658); empata en T3d (a qué sector va quien cambia: 0,659 contra 0,661 de la logística con estado actual; sólo 1.683 personas).
- **Patrón:** gana cuando la pregunta es *si algo se movió*; empata cuando es *en qué nivel* estará la persona.
- Subgrupos: T3 mujeres 0,747, varones 0,714; los más jóvenes son los más difíciles (0,683). T4 parejo (0,770 / 0,773).

**Veredicto:** *se replica* en T3, T4, T2c y T4c (antes de los controles de 2.6).

![Figura 4](figuras/resumen_paper_vs_v0.png)

**Figura 4.** Margen del transformer sobre cada línea de base del paper: mortalidad (paper, gris) contra T1 (naranja) y T3 (azul) de v0. **a)** diferencia absoluta de AUL; **b)** ventaja relativa en C-MCC (la logística del paper, +177 %, queda fuera de escala). T3 reproduce el orden de magnitud del paper; T1 no tiene ventaja.

#### 2.3.4 Variación por el pre-entrenamiento (fase 4b)

Todas las cifras de arriba parten de un mismo pre-entrenamiento (semilla 0). En la fase 4b se ajustaron también los otros dos pre-entrenados de v0 (semillas 1 y 2, 3 ajustes cada uno):

| Tarea | v0 s0 | v0 s1 | v0 s2 | Rango |
|---|---|---|---|---|
| T1 (AUL) | 0,619 | 0,617 | 0,611 | 0,007 |
| T3 (AUL) | 0,725 | 0,728 | 0,730 | 0,005 |
| T4 (AUC macro) | 0,772 | 0,777 | 0,777 | 0,004 |
| T2c (AUC macro) | 0,741 | 0,743 | 0,741 | 0,002 |

- El azar del pre-entrenamiento mueve los resultados entre 0,002 y 0,007. **El s0 es el mejor en T1 y el peor en T3 y T4**, así que las cifras de T3 y T4 de v0 son algo conservadoras.
- No cambia ninguna conclusión: la diferencia con los comparadores (0,02 a 0,08 en T3 y T4) es varias veces mayor que este rango, y los empates de T1 siguen siendo empates.

![Figura 5](figuras/resumen_semillas_pre.png)

**Figura 5.** Los tres pre-entrenados de v0 (media de 3 ajustes finos cada uno, test) frente al GRU y a la mejor línea de base con variables de tiempo. La banda celeste es el rango entre pre-entrenados: mucho más chico que la distancia a las líneas de base, salvo en T1 (frente al GRU) y en T3 (frente a la logística con tiempo), donde ya había empate.

El paper usa una semilla de pre-entrenamiento para predecir (las 3 réplicas que informa son para el espacio de conceptos).

### 2.4 Espacio de conceptos

**Paper.** (i) Vista global con PaCMAP: los tokens se agrupan por tipo (salud, ocupación, municipio, ingreso). (ii) Estructura fina: los 100 niveles de ingreso «perfectamente ordenados»; los vecinos del año 1963 son 1962 y 1964; diagnósticos por capítulo de ICD-10, ocupaciones por grupo de ISCO-08; «errores» con sentido (implante cardíaco junto a cardiopatías). (iii) Robustez: 3 modelos con inicializaciones y subconjuntos distintos, test de aleatorización (p ≈ 3·10⁻⁴); ningún token es vecino de más del 2 % de los demás (sin *hubs*); no sesgado hacia tokens frecuentes.

**v0** (509 tokens no especiales; 3 semillas de 150 épocas y una de 30; 1.000 permutaciones):

| Medida | Observado | Azar |
|---|---|---|
| Salario: los 4 vecinos más cercanos a ≤ 5 percentiles | **1,00** (los 4 modelos) | 0,10 |
| Salario: Spearman entre distancia y diferencia de percentil | 0,83-0,84 | 0 |
| Salario: \|Spearman\| con la 1.ª componente principal | 0,91-0,93 | |
| Año de nacimiento: 4 vecinos a ≤ 3 años | 0,95-0,96 | 0,08 |
| Rama: los 5 vecinos comparten sector (letra) | 0,39-0,41 | 0,22 |
| Rama: comparten división (2 dígitos) | 0,12-0,14 | 0,03 |
| Provincia: los 3 vecinos comparten región | 0,44-0,49 | 0,15 |
| Reproducibilidad entre semillas (Spearman de distancias) | 0,72-0,73 | 0,00 |

- **Global:** salarios y años de nacimiento forman curvas ordenadas y separadas; tamaño, antigüedad de la empresa y sexo quedan compactos; ramas y provincias forman nubes sin sectores separados a simple vista (mapas en `fase5/`, también en 3D interactivo).
- **Fino:** el orden del salario es tan limpio como en el paper (`REM_000`, salario nulo, tiene como vecinos a los percentiles más bajos). Los años de nacimiento están ordenados localmente, pero la curva global se dobla en herradura a 150 épocas (a 30 épocas era más recta). Las vecindades de ramas tienen sentido parcial: comida y bebida junto a alojamiento y comidas para llevar; transporte de pasajeros junto a transporte de cargas; Buenos Aires junto a CABA y partidos del GBA, después Córdoba y Santa Fe. Pero la mayoría de los vecinos de una rama no son de su sector.
- **Robustez:** las 3 semillas comparten estructura (0,72-0,73; los nulos dan 0; el modelo de 30 épocas se parece a los de 150 casi tanto: 0,70). Mucho más en salario y años (0,74-0,86) que en ramas (0,37-0,40) y provincias (0,31-0,41).
- **Hubs:** sí hay. Los 14 tokens de rama agregada a 2 dígitos son vecinos de muchos (grado de entrada mediano 10, máximo 19, contra mediana 4 de las ramas finas), y unas pocas ramas de servicios a empresas (inmobiliarios, seguridad, contabilidad) aparecen como vecinas de casi todo. Crece con el entrenamiento (asimetría del grado 0,39 a 30 épocas, 0,94-1,33 a 150).
- No se midió el sesgo hacia tokens frecuentes.

![Figura 6](figuras/fig2_conceptos.png)

**Figura 6.** Espacio de conceptos (réplica de la Fig. 4 del paper más las medidas de robustez de su sección 4.6). **a)** PaCMAP de los 509 tokens: percentiles salariales y años de nacimiento en curvas ordenadas; recuadro con las provincias. **b)** similitud coseno entre percentiles y entre años (banda diagonal = orden local). **c)** pureza de las vecindades de ramas y provincias contra el azar (barra gris). **d)** reproducibilidad entre semillas por tipo de token. **e)** grado de entrada (*hubs*) a 30 y 150 épocas.

**Veredicto:** *se replica bastante*: el orden del ingreso y de los años, la agrupación por clasificación (más moderada que en el paper) y la robustez entre entrenamientos. **No se replica** la ausencia de *hubs*.

### 2.5 Resúmenes de personas

#### Vista general del espacio

**Paper.** Con DensMAP, las personas se ordenan en un continuo de baja a alta probabilidad estimada de muerte; una región de alto riesgo con mayoría de mayores y una fracción de muertes reales, otra de bajo riesgo con jóvenes y una sola muerte (cuyas causas son difíciles de predecir).

**v0** (vectores de 18.337 personas de test para T1 y 15.316 para T3, más el pre-entrenado sin ajustar como control). Medida que no depende de la proyección: qué fracción de los 5 vecinos más cercanos comparte un atributo (submuestra de 4.000; entre paréntesis, el azar):

| Modelo | Resultado `y` | Salario | Rama | Tamaño | Edad |
|---|---|---|---|---|---|
| T1 ajustado | 0,742 (0,729) | **0,731** (0,334) | 0,424 (0,205) | 0,614 (0,364) | 0,559 (0,335) |
| T3 ajustado | 0,827 (0,812) | 0,601 (0,333) | **0,615** (0,203) | 0,597 (0,367) | 0,573 (0,336) |
| Pre-entrenado | 0,734 (0,716) | 0,657 (0,334) | 0,537 (0,205) | **0,679** (0,362) | 0,416 (0,335) |

- **El espacio se organiza por quiénes son las personas, no por lo que les pasa.** Los vecinos casi no comparten el resultado (0,742 contra 0,729 en T1).
- A escala gruesa, la tasa de salida observada sí varía por el mapa y acompaña al salario; lo que no pasa es que los vecinos inmediatos compartan el resultado.
- El ajuste fino reorienta el espacio hacia su tarea (T1 refuerza el salario; T3, la rama) e incorpora edad y antigüedad, que el pre-entrenado casi no tenía.
- **Réplica de la figura de proyecciones del paper** (Fig. A.5: DensMAP, UMAP, PaCMAP; acá figura suplementaria 1 del manuscrito): aparece el mismo gradiente de la probabilidad *predicha*, pero es en parte mecánico (la predicción sale del mismo vector); la tasa *observada* sigue la dirección general con mucho ruido.

![Figura 7](figuras/fig5_personas.png)

**Figura 7.** Espacio de personas (réplica de la Fig. 5A-G del paper). **a, b)** DensMAP del modelo ajustado a T1 (18.337 personas), en celdas hexagonales: percentil salarial medio y tasa de salida observada. **c)** pureza de los 5 vecinos menos el azar, por atributo y por resultado. **d)** SmoothGrad: peso de los eventos según su antigüedad (1 = proporcional a su cantidad).

![Figura 8](figuras/figS1_proyecciones.png)

**Figura 8.** Réplica de la Fig. A.5 del paper: DensMAP, UMAP y PaCMAP. **a-c)** conceptos (pre-entrenado, semilla 0). **d-f)** personas de test coloreadas por la probabilidad predicha de salir en T1 (sin calibrar): el mismo gradiente que el paper. **g-i)** las mismas personas con la tasa de salida observada, en celdas de 5 o más personas: sigue la dirección general con mucho más ruido.

**Veredicto:** *no se replica.* El gradiente del paper aparece sólo como gradiente de la predicción, no del resultado observado.

#### Direcciones con TCAV

**Paper.** TCAV separa conceptos de direcciones al azar: puesto directivo e ingreso alto empujan hacia «sobrevive»; varón, trabajador calificado y diagnóstico mental, hacia «muere» (Mann-Whitney).

**v0.** **Degenerado.** Los puntajes son 0 o 1 e iguales para las dos clases, y los signos cambian entre la última y la penúltima capa. La causa es estructural: la cabeza es casi lineal sobre el resumen de la persona, así que el gradiente apunta casi igual para todos (coseno medio 0,98 entre pares en T1); el puntaje sólo dice si una dirección sube o baja el logit para todos a la vez. Con esa salvedad, en T1 suben el riesgo de salida: mujer, empresa chica, salario bajo, edad mayor; lo bajan: empresa grande, salario alto, joven. Los conceptos sí son legibles de forma lineal (exactitud de los CAV 0,73-0,98).

**Veredicto:** *no se replica.*

#### Saliency

**Paper.** Atención y saliency sobre secuencias individuales; «confirman lo anterior» (SI, ejemplos).

**v0.** SmoothGrad agregado sobre 2.000 personas en T1 y 1.795 en T3 (el paper no lo hace agregado):

- **La historia reciente pesa más:** los tokens de los últimos 24 meses reciben 1,8 a 2,2 veces lo que les toca por cantidad; los de hace más de 5 años, 0,5 a 0,6. Igual en las dos clases y en las dos tareas.
- El token de antigüedad de la empresa pesa de más (1,4); rama y salario, de menos. El perfil de quienes salen y de quienes no es casi idéntico.
- No se encontró que el modelo mire más los eventos de cambio de empresa (con un detector de cambio burdo).

**Veredicto:** *sin contraparte cuantitativa en el paper.*

### 2.6 Pruebas que el paper no hace

Estas pruebas no están en el paper y cambian la lectura de 2.3 y 2.5.

#### Pre-entrenar o no

| Tarea | Pre-entrenado | Sin pre-entrenar | Diferencia |
|---|---|---|---|
| T1 (AUL) | 0,619 | 0,563 | +0,056 |
| T3 (AUL) | 0,725 | 0,639 | +0,086 |
| T4 (AUC macro) | 0,772 | 0,686 | +0,086 |
| T2 (QWK) | 0,830 | 0,745 → **0,818**ᵃ | ≈ 0 |

ᵃ La corrida original no había convergido; la que convergió (sin atributos de último valor) iguala al pre-entrenado (0,818 contra 0,822).

- **Pre-entrenar es necesario para que el transformer compita** en T1, T3 y T4: sin él queda cerca de la tabla de vida. También sin los atributos de último valor (T1 0,606 contra 0,539; T3 0,661 contra 0,589; T4 0,749 contra 0,673).
- En T2 no hay evidencia de que ayude. El GRU, sin pre-entrenar, alcanza al transformer pre-entrenado en T1 y T2.

#### Tiempo destruido

Permutar fechas y edades entre los eventos de cada persona y **reajustar** el modelo así:

- **T3:** 0,725 → 0,710 (−0,015*); sigue por encima del GRU. El orden y el momento aportan poco.
- **T4:** 0,772 → 0,738 (−0,035*); cae por debajo del GRU. Acá el tiempo sí importa.
- Sin reajustar, las caídas son mayores en todas las tareas (T1 −0,031, T2 −0,065, T3 −0,017, T4 −0,071), pero exageran la dependencia.

#### Sin atributos de último valor (control de fuga)

Pre-entrenamiento y ajuste nuevos sin rama, provincia ni antigüedad de la empresa:

| Caída | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| Transformer | −0,013* | −0,007* | −0,064* | −0,023* |
| GRU | −0,030* | −0,006* | −0,105* | −0,047* |
| FFNN | −0,025* | −0,012* | −0,064* | −0,018* |
| Logística | −0,032* | −0,012* | −0,061* | −0,050* |

- **El transformer no es el que más cae**, así que la ventaja en T3 y T4 no viene de la fuga. Sin esos atributos la conserva frente a los métodos de conteos (T3 0,661 contra 0,624; T4 0,749 contra 0,699).
- La caída es una cota superior de la fuga: la rama de 2015 también es información legítima. El grupo que no puede tener fuga (relación terminada antes del corte) cae igual en T3 (0,067 contra 0,063), pero es chico (484 personas; sin conclusión limpia).

#### Líneas de base con variables de tiempo (el control más exigente)

Logística y FFNN con 20 variables de tiempo calculadas de la historia hasta el corte: antigüedad en la relación principal; meses desde el último cambio de empleador, tamaño y rama; número de esos cambios en 12, 24 y 60 meses; meses sin registro; variación del salario a 12 y 36 meses. Transformer menos la mejor de esas líneas de base:

| | T1 (AUL) | T2 (QWK) | T3 (AUL) | T4 (AUC macro) |
|---|---|---|---|---|
| Con todos los atributos | **−0,016*** (logística 0,634) | +0,008* | −0,006 (empate; logística 0,731) | **+0,031*** (0,741) |
| Sin atributos de último valor | −0,013* | 0,000 | −0,031* | +0,011* |

- **La logística con tiempo le gana al transformer en T1**, la ventaja en T3 desaparece y en T4 se achica a 0,03 (0,01 sin último valor).
- Las variantes **T2c (+0,065*) y T4c (+0,014*)** conservan la ventaja.
- Con los pre-entrenados s1 y s2 (2.3.4) la lectura no cambia: T1 0,611-0,619 contra 0,634; T3 0,725-0,730 contra 0,731; T4 0,772-0,777 contra 0,741.
- **Lectura:** lo que el transformer saca de la historia en T1 y T3 son, en buena medida, magnitudes simples de tiempo que un modelo lineal aprovecha igual. Sólo en T4 y en las variantes de dirección del cambio queda una ventaja consistente, y no se midió qué parte de ella es secuencia propiamente dicha.

![Figura 9](figuras/fig4_controles.png)

**Figura 9.** Diferencias pareadas entre el transformer pre-entrenado y cada línea de base, con todos los atributos (azul) y sin los de último valor (naranja). Fondo gris: líneas de base con las 20 variables de tiempo. A la derecha del cero gana el transformer. Esta prueba no está en el paper.

#### Qué hay dentro del resumen de una persona (sondas lineales, fase 9)

Reemplaza al TCAV con un análisis que admite referencias: modelos lineales que leen variables de la representación pre-entrenada, comparados con representaciones sin tiempo.

- **Atributos estáticos** (rama, tamaño, salario, edad): la representación los lee igual que un vector de proporciones de tokens (exactitud balanceada 0,82 a 0,97 en ambos).
- **Dinámica:** contra proporciones parecía tener 2 a 6 veces más información (p. ej., cambios de empleador en 60 meses: R² 0,55 contra 0,22). Pero contra el logaritmo de los conteos más el largo de la historia la ventaja desaparece en buena parte (0,48), y **permutar las fechas o el orden casi no cambia las sondas**. Un encoder sin entrenar no tiene esa dinámica: viene del pre-entrenamiento.
- **Resto genuino:** meses sin registro (0,49 contra 0,29), cambios en ventanas cortas y sobre todo si había salario registrado 12 meses antes del corte (0,43 contra 0,04). Son variables que comparan momentos de la historia. La variación salarial no se lee linealmente en ningún espacio.
- **Estabilidad:** las sondas son estables entre semillas, pero la geometría fina no: entre pre-entrenamientos coinciden 41-48 % de los 10 vecinos más cercanos y entre ajustes finos sólo 12-22 %; las tipologías de Ward (k = 8) coinciden poco (ARI 0,12-0,22, contra 0,45 al repetirlas sobre mitades de personas con la misma semilla). **Las tipologías construidas sobre este espacio no pueden presentarse como hallazgos sustantivos.**
- **Intervenciones:** respuestas con el signo esperado pero chicas. Subir 10 percentiles el salario del último año baja el logit de salida 0,04 (el desvío entre personas es 0,69); atrasar las fechas dos años lo sube 0,19.

![Figura 10](figuras/fig6_sondas.png)

**Figura 10.** Sondas lineales sobre variables de dinámica (R² en test). **a)** vector pre-entrenado contra referencias sin tiempo (proporciones; log de conteos más largo de la historia). **b)** el mismo vector con fechas u orden permutados y un encoder sin entrenar.

![Figura 11](figuras/fig7_estabilidad.png)

**Figura 11.** Estabilidad del espacio de personas. **a)** R² de las sondas en los tres pre-entrenamientos (estable). **b)** fracción de los 10 vecinos que coincide entre semillas (azar 0,25 %). **c)** acuerdo entre tipologías de Ward (k = 8): entre mitades de personas con la misma semilla (gris) y entre semillas (azul).

---

## 3. Discusión: qué afirmaciones del paper se sostienen en v0

| Afirmación del paper | En v0 |
|---|---|
| El modelo construye representaciones con estructura a partir de secuencias de eventos | **Sí.** Salario y años ordenados, sector y región por encima del azar, reproducible entre semillas |
| El espacio de conceptos captura el carácter ordinal de ingreso y años | **Sí** (ingreso igual de limpio; años sólo en lo local) |
| Los tokens se agrupan según los sistemas de clasificación | **A medias.** Real pero moderado (41 % de los vecinos del mismo sector) |
| El espacio converge a algo parecido entre entrenamientos | **Sí** (Spearman 0,72), más en ordinales que en ramas |
| No hay *hubs* ni sesgo hacia tokens frecuentes | **No** en *hubs*; el sesgo por frecuencia no se midió |
| Predice con más precisión que las líneas de base («~11 %») | **Sólo en las tareas de movilidad** (T3, T4, T2c, T4c). Empata en T1 (análogo a mortalidad) y T2 |
| La regresión logística queda muy por debajo | **No.** Empata en T1; queda 0,04 abajo en T3 |
| Un RNN extrae casi la misma señal en personalidad | **Sí, en el análogo (T2)**, y también en T1 |
| El espacio de personas se organiza como un continuo del riesgo | **No.** Se organiza por salario, rama y tamaño |
| TCAV identifica qué conceptos empujan la predicción | **No.** Degenerado por la forma de la cabeza |
| Saliency confirma lo anterior | Sin contraparte; v0 encuentra que la historia reciente pesa ~2 veces |
| Las representaciones sirven para generar hipótesis y como fenotipo para otras tareas | **Con cuidado:** las sondas son estables pero la geometría fina no; las tipologías no se sostienen entre semillas |
| Evita variables hechas a mano | **Lo hace**, pero un puñado de variables de tiempo hechas a mano iguala o supera al transformer en T1 y T3 |

**Lectura general.** Se replica la parte de **representación** (pre-entrenamiento estable, espacio de conceptos ordenado y robusto) y, en las tareas de movilidad, la **magnitud relativa** de la ventaja sobre el GRU y la FFNN. No se replican la ventaja en la tarea análoga a la mortalidad, la debilidad de la logística, la organización del espacio de personas por el resultado ni un TCAV informativo. Y los controles que el paper no hace muestran que la ventaja que queda es chica (0,01 a 0,03) y se concentra en una tarea.

**Por qué puede diferir** (hipótesis, no probada con estos datos): la mortalidad del paper depende de una combinación compleja de salud, edad e ingreso registrada en miles de tipos de eventos diarios; las tareas de v0 se explican en buena parte por el estado actual de la persona y por pocas magnitudes de tiempo, que un modelo lineal capta. Con una señal débil (T1 llega a AUC 0,64), la geometría del espacio de personas la dominan las diferencias más grandes entre personas (salario, rama), no el resultado.

---

## 4. Lo que el paper hace y v0 no

- Tarea de personalidad real y tareas de emigración (v0 tiene análogos, no las mismas).
- Búsqueda bayesiana de hiperparámetros para el modelo y las líneas de base (v0 sólo eligió la tasa de aprendizaje en T1; la FFNN usa la configuración del original).
- Rendimiento por largo de la secuencia y por grupos cruzados de edad y sexo (Fig. 2B-D). v0 sólo tiene sexo y edad por separado. **Se puede calcular con las predicciones guardadas, sin entrenar nada.**
- Recall según la distancia al evento (Fig. A.6); lo más cercano es la prueba de T1 contra 2021.
- Sesgo del espacio de conceptos hacia tokens frecuentes.
- Model card y auditoría de equidad.
- Logística sobre conteos por año (v0 usa proporciones sobre toda la ventana) y pérdida asimétrica con ridge y SGD (v0 usa sklearn con clases balanceadas).

## 5. Limitaciones de v0

- **Semillas.** Las líneas de base sin pre-entrenar, la logística, el modelo sin último valor y las líneas de base con tiempo tienen una semilla. El pre-entrenamiento sí tiene 3 (2.3.4).
- **Un solo corte** (2015); sólo T1 se probó contra 2021.
- **Fuga.** No se puede separar del todo de la información legítima; los controles la acotan.
- **Variables de tiempo.** Las 20 son una elección entre muchas; una línea de base mejor afinada podría achicar más la ventaja de T4.
- **Población.** Sólo empleo asalariado registrado privado, muestra del 3 %, salarios con ruido de ±3 % por anonimización. No vale para el empleo no registrado ni el público.
- **Uso.** No sirve para decisiones sobre individuos ni para lecturas causales (el paper pide lo mismo).

## Fuentes

- Datos y tareas: `informes/fase0.md` a `fase4.md`, `qa_mler.md`, `validacion_mler.md`.
- Pre-entrenamiento y conceptos: `informes/fase3.md`, `fase4.md`, `fase5.md` y `fase5/resultados.md`.
- Predicción: `informes/fase6.md` (T1, subgrupos, calibración, 2021), `fase6b.md` (T2-T4) y `fase6/`, `fase6b/`.
- Espacio de personas, TCAV y saliency: `informes/fase7.md`.
- Controles y variantes: `informes/fase8.md`.
- Sondas, estabilidad e intervenciones: `informes/fase9.md`.
- Variación por pre-entrenamiento: `v1_1/informes/fase4/fase4b.md` (commit `cfd5eb2`).
- Síntesis previas: `informes/informe_final.md` (secciones 3.7 y 3.8) y `informes/manuscrito_preliminar.md`.
- Paper: Savcisens, G. et al. (2023). *Using Sequences of Life-events to Predict Human Lives*. arXiv:2306.03009v1.
- Figuras: 3, 6, 7, 8, 9, 10 y 11 son las del manuscrito (`python -m labor2vec.analisis.figuras_manuscrito`); 1, 4 y 5 son propias de este resumen (`PYTHONPATH=src .venv/bin/python scripts/figuras_resumen_life2vec.py`, con números copiados de los informes); la 2 y la tabla del anexo salen de `PYTHONPATH=src .venv/bin/python -m labor2vec.analisis.esquema_docs` (con `--anexo`, la tabla). Todas en `informes/figuras/` (PNG y PDF).

---

## Anexo. El documento completo del trabajador de la Figura 2

El trabajador es inventado (varón, nacido en 1980), pero su documento se arma con la función del modelo (`construir_documento`) y el vocabulario real, así que es exactamente lo que recibiría labor2vec. Tiene 790 tokens: los 4 del fondo y 131 eventos de 6 tokens. Valores elegidos para el ejemplo:

- **Relación A** (marzo de 2003 a agosto de 2008): comercio minorista no especializado (`RAMA_5211`), 10 a 50 personas (`TAM_3`), empresa iniciada en 2001-2005 (`ANT_2`); el percentil salarial sube de 50 a 62.
- **Relación B** (marzo de 2011 a diciembre de 2015): transporte automotor de cargas (`RAMA_6021`), 50 a 200 personas (`TAM_2`), empresa iniciada en 2006-2010 (`ANT_3`); el percentil sube de 78 a 85.
- **Relación C** (febrero a agosto de 2014, en paralelo con B): limpieza de edificios (`RAMA_7493`), hasta 10 personas (`TAM_4`), empresa posterior a 2010 (`ANT_4`); percentil 15.
- Todas en Córdoba (`PROV_14`). En los meses con dos relaciones va primero la más antigua (B). El segmento recorre el ciclo 2, 3, 1 evento por evento; el fondo va con posición 0, edad 0 y segmento 1. Posición: días desde el 1-1-1996 hasta el día 15 del mes.

| # | Mes | Relación | Tokens | Edad | Posición (días) | Segmento |
|---|---|---|---|---|---|---|
| — | — | fondo | `[CLS] SEXO_V NAC_1980 [SEP]` | 0 | 0 | 1 |
| 1 | mar 2003 | A | `REM_050 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 22 | 2.630 | 2 |
| 2 | abr 2003 | A | `REM_050 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 22 | 2.661 | 3 |
| 3 | may 2003 | A | `REM_050 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 22 | 2.691 | 1 |
| 4 | jun 2003 | A | `REM_051 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 22 | 2.722 | 2 |
| 5 | jul 2003 | A | `REM_051 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.752 | 3 |
| 6 | ago 2003 | A | `REM_051 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.783 | 1 |
| 7 | sep 2003 | A | `REM_051 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.814 | 2 |
| 8 | oct 2003 | A | `REM_052 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.844 | 3 |
| 9 | nov 2003 | A | `REM_052 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.875 | 1 |
| 10 | dic 2003 | A | `REM_052 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.905 | 2 |
| 11 | ene 2004 | A | `REM_052 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.936 | 3 |
| 12 | feb 2004 | A | `REM_053 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.967 | 1 |
| 13 | mar 2004 | A | `REM_053 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 2.996 | 2 |
| 14 | abr 2004 | A | `REM_053 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 3.027 | 3 |
| 15 | may 2004 | A | `REM_053 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 3.057 | 1 |
| 16 | jun 2004 | A | `REM_053 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 23 | 3.088 | 2 |
| 17 | jul 2004 | A | `REM_054 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.118 | 3 |
| 18 | ago 2004 | A | `REM_054 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.149 | 1 |
| 19 | sep 2004 | A | `REM_054 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.180 | 2 |
| 20 | oct 2004 | A | `REM_054 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.210 | 3 |
| 21 | nov 2004 | A | `REM_055 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.241 | 1 |
| 22 | dic 2004 | A | `REM_055 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.271 | 2 |
| 23 | ene 2005 | A | `REM_055 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.302 | 3 |
| 24 | feb 2005 | A | `REM_055 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.333 | 1 |
| 25 | mar 2005 | A | `REM_056 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.361 | 2 |
| 26 | abr 2005 | A | `REM_056 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.392 | 3 |
| 27 | may 2005 | A | `REM_056 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.422 | 1 |
| 28 | jun 2005 | A | `REM_057 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 24 | 3.453 | 2 |
| 29 | jul 2005 | A | `REM_057 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.483 | 3 |
| 30 | ago 2005 | A | `REM_057 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.514 | 1 |
| 31 | sep 2005 | A | `REM_057 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.545 | 2 |
| 32 | oct 2005 | A | `REM_057 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.575 | 3 |
| 33 | nov 2005 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.606 | 1 |
| 34 | dic 2005 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.636 | 2 |
| 35 | ene 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.667 | 3 |
| 36 | feb 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.698 | 1 |
| 37 | mar 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.726 | 2 |
| 38 | abr 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.757 | 3 |
| 39 | may 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.787 | 1 |
| 40 | jun 2006 | A | `REM_058 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 25 | 3.818 | 2 |
| 41 | jul 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 3.848 | 3 |
| 42 | ago 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 3.879 | 1 |
| 43 | sep 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 3.910 | 2 |
| 44 | oct 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 3.940 | 3 |
| 45 | nov 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 3.971 | 1 |
| 46 | dic 2006 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.001 | 2 |
| 47 | ene 2007 | A | `REM_059 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.032 | 3 |
| 48 | feb 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.063 | 1 |
| 49 | mar 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.091 | 2 |
| 50 | abr 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.122 | 3 |
| 51 | may 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.152 | 1 |
| 52 | jun 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 26 | 4.183 | 2 |
| 53 | jul 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.213 | 3 |
| 54 | ago 2007 | A | `REM_060 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.244 | 1 |
| 55 | sep 2007 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.275 | 2 |
| 56 | oct 2007 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.305 | 3 |
| 57 | nov 2007 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.336 | 1 |
| 58 | dic 2007 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.366 | 2 |
| 59 | ene 2008 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.397 | 3 |
| 60 | feb 2008 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.428 | 1 |
| 61 | mar 2008 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.457 | 2 |
| 62 | abr 2008 | A | `REM_061 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.488 | 3 |
| 63 | may 2008 | A | `REM_062 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.518 | 1 |
| 64 | jun 2008 | A | `REM_062 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 27 | 4.549 | 2 |
| 65 | jul 2008 | A | `REM_062 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 28 | 4.579 | 3 |
| 66 | ago 2008 | A | `REM_062 TAM_3 RAMA_5211 PROV_14 ANT_2 [SEP]` | 28 | 4.610 | 1 |
| 67 | mar 2011 | B | `REM_078 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 30 | 5.552 | 2 |
| 68 | abr 2011 | B | `REM_078 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 30 | 5.583 | 3 |
| 69 | may 2011 | B | `REM_078 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 30 | 5.613 | 1 |
| 70 | jun 2011 | B | `REM_079 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 30 | 5.644 | 2 |
| 71 | jul 2011 | B | `REM_079 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.674 | 3 |
| 72 | ago 2011 | B | `REM_079 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.705 | 1 |
| 73 | sep 2011 | B | `REM_079 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.736 | 2 |
| 74 | oct 2011 | B | `REM_080 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.766 | 3 |
| 75 | nov 2011 | B | `REM_080 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.797 | 1 |
| 76 | dic 2011 | B | `REM_080 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.827 | 2 |
| 77 | ene 2012 | B | `REM_080 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.858 | 3 |
| 78 | feb 2012 | B | `REM_080 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.889 | 1 |
| 79 | mar 2012 | B | `REM_081 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.918 | 2 |
| 80 | abr 2012 | B | `REM_081 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.949 | 3 |
| 81 | may 2012 | B | `REM_081 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 5.979 | 1 |
| 82 | jun 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 31 | 6.010 | 2 |
| 83 | jul 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.040 | 3 |
| 84 | ago 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.071 | 1 |
| 85 | sep 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.102 | 2 |
| 86 | oct 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.132 | 3 |
| 87 | nov 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.163 | 1 |
| 88 | dic 2012 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.193 | 2 |
| 89 | ene 2013 | B | `REM_082 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.224 | 3 |
| 90 | feb 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.255 | 1 |
| 91 | mar 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.283 | 2 |
| 92 | abr 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.314 | 3 |
| 93 | may 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.344 | 1 |
| 94 | jun 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 32 | 6.375 | 2 |
| 95 | jul 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.405 | 3 |
| 96 | ago 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.436 | 1 |
| 97 | sep 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.467 | 2 |
| 98 | oct 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.497 | 3 |
| 99 | nov 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.528 | 1 |
| 100 | dic 2013 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.558 | 2 |
| 101 | ene 2014 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.589 | 3 |
| 102 | feb 2014 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.620 | 1 |
| 103 | feb 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 33 | 6.620 | 2 |
| 104 | mar 2014 | B | `REM_083 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.648 | 3 |
| 105 | mar 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 33 | 6.648 | 1 |
| 106 | abr 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.679 | 2 |
| 107 | abr 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 33 | 6.679 | 3 |
| 108 | may 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.709 | 1 |
| 109 | may 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 33 | 6.709 | 2 |
| 110 | jun 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 33 | 6.740 | 3 |
| 111 | jun 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 33 | 6.740 | 1 |
| 112 | jul 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.770 | 2 |
| 113 | jul 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 34 | 6.770 | 3 |
| 114 | ago 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.801 | 1 |
| 115 | ago 2014 | C | `REM_015 TAM_4 RAMA_7493 PROV_14 ANT_4 [SEP]` | 34 | 6.801 | 2 |
| 116 | sep 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.832 | 3 |
| 117 | oct 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.862 | 1 |
| 118 | nov 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.893 | 2 |
| 119 | dic 2014 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.923 | 3 |
| 120 | ene 2015 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.954 | 1 |
| 121 | feb 2015 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 6.985 | 2 |
| 122 | mar 2015 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 7.013 | 3 |
| 123 | abr 2015 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 7.044 | 1 |
| 124 | may 2015 | B | `REM_084 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 7.074 | 2 |
| 125 | jun 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 34 | 7.105 | 3 |
| 126 | jul 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.135 | 1 |
| 127 | ago 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.166 | 2 |
| 128 | sep 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.197 | 3 |
| 129 | oct 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.227 | 1 |
| 130 | nov 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.258 | 2 |
| 131 | dic 2015 | B | `REM_085 TAM_2 RAMA_6021 PROV_14 ANT_3 [SEP]` | 35 | 7.288 | 3 |
