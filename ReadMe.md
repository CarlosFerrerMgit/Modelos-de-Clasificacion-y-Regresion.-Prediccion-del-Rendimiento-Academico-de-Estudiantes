# Modelos de Regresión y Clasificación: Predicción del Rendimiento Académico de Estudiantes

> **Módulo 11: Regresión y Clasificación (Opcional)**  
> **Python 3.12+ (Entorno de desarrollo en VS Code)**  
> **Fecha: Noviembre 2026**

## 📌 1. Contexto y Objetivo de Negocio

En el ámbito educativo, anticipar tanto la calificación que obtendrá un estudiante como su riesgo de suspender permite intervenir a tiempo mediante tutorías personalizadas, seguimiento de asistencia o ajustes en la planificación del estudio.

El objetivo de este proyecto es desarrollar un flujo completo de **Machine Learning supervisado** sobre un conjunto de **1.000 estudiantes** (`dataset_estudiantes.csv`) para resolver dos problemas complementarios:

1. **Predicción de la calificación final (Regresión):** Estimar la nota numérica (`nota_final`, en escala de 0 a 100) a partir de los hábitos de estudio, historial previo y características del alumno.
2. **Detección temprana de aprobado/suspenso (Clasificación):** Predecir si el estudiante superará la asignatura (`aprobado = 1` cuando `nota_final >= 60`, o `0` en caso contrario).

## 📁 2. Estructura del Proyecto

```text
Proyecto/
├── data/
│   ├── raw/
│   │   └── dataset_estudiantes.csv        # Conjunto de datos original (1.000 registros, 11 columnas)
│   └── processed/
│       ├── estudiantes_eda.csv            # Dataset auditado tras el análisis exploratorio
│       ├── df_regresion.csv               # Datos limpios, codificados y escalados para regresión
│       └── df_clasificacion.csv           # Datos limpios, codificados y escalados para clasificación
├── figuras/
│   ├── 01_MatrizdeCorrelación.png         # Mapa de calor de correlaciones numéricas (EDA)
│   ├── 02_GestióndeOutliers.png           # Diagramas de caja para evaluación de valores atípicos
│   ├── 03_RegresiónLineal.png             # Comparativa de valores reales vs. predichos
│   ├── 04_CaracterisiticasImportantes.png # Peso de las variables en el modelo de regresión
│   ├── 05_MatrixdeConfusión.png           # Matriz de confusión del modelo de clasificación
│   └── 06_CaracteristicasenlaRegrasiónL.png # Variables más influyentes en la regresión logística
├── modelos/
│   ├── modelo_regresion.pkl               # Modelo ganador de regresión serializado
│   └── modelo_clasificacion.pkl           # Modelo ganador de clasificación serializado
├── notebooks/
│   ├── 01_EDA.ipynb                       # Análisis exploratorio de datos
│   ├── 02_Preprocesamiento.ipynb          # Limpieza, imputación, codificación y escalado
│   ├── 03_Regresion.ipynb                 # Entrenamiento y validación de modelos de regresión
│   └── 04_Clasificacion.ipynb             # Entrenamiento y validación de modelos de clasificación
└── README.md                              # Informe técnico del proyecto
```

## 📊 3. Descripción del Conjunto de Datos

El dataset consta de **1.000 observaciones** y **11 variables** (9 predictoras y 2 variables objetivo):

| Variable | Tipo | Descripción |
| :--- | :--- | :--- |
| `horas_estudio_semanal` | Numérica continua | Horas dedicadas al estudio por semana (rango: 1 a 25 h). |
| `nota_anterior` | Numérica continua | Calificación obtenida en la convocatoria previa (0 a 100). |
| `tasa_asistencia` | Numérica continua | Porcentaje de asistencia a clase (20% a 100%). |
| `horas_sueno` | Numérica continua | Promedio de horas diarias de descanso (4 a 10 h). |
| `edad` | Numérica entera | Edad del alumno (18 a 29 años). |
| `nivel_dificultad` | Categórica ordinal | Dificultad percibida para el estudio (`Fácil`, `Medio`, `Difícil`). |
| `tiene_tutor` | Categórica binaria | Disponibilidad de apoyo con tutor (`Sí`, `No`). |
| `horario_estudio_preferido` | Categórica nominal | Franja horaria habitual (`Mañana`, `Tarde`, `Noche`). |
| `estilo_aprendizaje` | Categórica nominal | Metodología preferida (`Visual`, `Auditivo`, `Kinestésico`, `Lectura/Escritura`). |
| **`nota_final`** | **Target Regresión** | Calificación final obtenida entre 0 y 100. |
| **`aprobado`** | **Target Clasificación** | Indicador binario: `1` si `nota_final >= 60`, `0` en caso contrario. |

## 🛠️ 4. Análisis Exploratorio de Datos

Durante la fase exploratoria se auditó la calidad del dato y las relaciones principales entre variables:

- **Integridad de los datos:** No se detectaron filas duplicadas, conservando el 100% de la muestra.
- **Identificación de valores nulos:** Se localizaron nulos en tres columnas: `horas_sueno` (15%), `horario_estudio_preferido` (10%) y `estilo_aprendizaje` (5%). Las variables objetivo están completas.
- **Factores asociados al rendimiento:** La nota final media se sitúa en **71,44 puntos**. Las variables con mayor correlación lineal positiva respecto a `nota_final` son las **horas de estudio semanal** ($r = 0.51$), la **nota anterior** ($r = 0.47$) y la **tasa de asistencia** ($r = 0.32$).
- **Desbalanceo de clases:** En la variable `aprobado`, el **89,8%** de los estudiantes aprueba frente a un **10,2%** de suspensos. Este hallazgo condiciona directamente la estrategia de partición y evaluación en el modelo de clasificación.

![Matriz de Correlación](figuras/01_MatrizdeCorrelación.png)

## 🛠️ 5. Preprocesamiento de Datos

Para preparar los datos de forma rigurosa antes del modelado, se aplicaron las siguientes transformaciones:

1. **Tratamiento de valores nulos:**
   - En `horas_sueno` (distribución simétrica con media y mediana en torno a 7 horas), los valores ausentes se imputaron con la **mediana** para no alterar la dispersión.
   - En `horario_estudio_preferido` y `estilo_aprendizaje`, se asignó la categoría `'No especificado'` para preservar la información sin eliminar registros.
2. **Evaluación de valores atípicos (*Outliers*):**
   - Mediante diagramas de caja (*boxplots*), rango intercuartílico (IQR) y Z-Score, se comprobó que los pocos valores extremos detectados corresponden a casos reales y válidos dentro del contexto académico (por ejemplo, alumnos con asistencia muy baja o dedicación intensiva), por lo que se mantuvieron en el dataset.

![Gestión de Outliers](figuras/02_GestióndeOutliers.png)

3. **Codificación de variables categóricas:**
   - Se utilizó `OrdinalEncoder` para `nivel_dificultad`, respetando su jerarquía natural (`Fácil` < `Medio` < `Difícil`).
   - Se aplicó `OneHotEncoder` sobre las variables nominales (`tiene_tutor`, `horario_estudio_preferido`, `estilo_aprendizaje`).
4. **Prevención de fuga de datos y escalado:**
   - Dado que `aprobado` se deriva directamente de `nota_final >= 60`, ambas variables objetivo se aislaron en conjuntos independientes (`df_regresion.csv` sin `aprobado` y `df_clasificacion.csv` sin `nota_final`).
   - Todas las variables predictoras se normalizaron al rango $[0, 1]$ mediante `MinMaxScaler`.

## 🛠️ 6. Modelado de Regresión

Para comprobar si el modelo realmente aprende patrones útiles y no se limita a memorizar los datos, se dividió el conjunto en un 80% para entrenamiento y un 20% para prueba. Además, en lugar de quedarnos con un único algoritmo, comparamos una regresión lineal clásica frente a versiones regularizadas (Ridge, Lasso, ElasticNet) y un modelo basado en árboles (Random Forest) para verificar qué enfoque generaliza mejor y evitar el sobreajuste.

### Resultados obtenidos
| Modelo | Train $R^2$ | Train MAE | Train RMSE | Test $R^2$ | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear** | 0.39 | 6.03 | 7.55 | 0.36 | 5.83 | 7.25 |
| **Ridge** | 0.39 | 6.03 | 7.55 | 0.36 | 5.82 | 7.24 |
| **Lasso** | 0.38 | 6.06 | 7.60 | **0.37** | **5.84** | **7.19** |
| **ElasticNet** | 0.32 | 6.40 | 7.97 | 0.32 | 6.04 | 7.47 |
| **RandomForest** | 0.91 | 2.34 | 2.96 | 0.33 | 6.04 | 7.40 |

Los modelos lineales (`Lasso`, `Ridge` y `LinearRegression`) mantienen un rendimiento prácticamente idéntico entre entrenamiento y prueba ($R^2 \approx 0.38 - 0.39$), cometiendo un error medio (**MAE**) de apenas **5,8 puntos** sobre una escala de 100. Por el contrario, `RandomForest` alcanza un $R^2 = 0.91$ en entrenamiento pero cae a $0.30$ en prueba, un claro ejemplo de sobreajuste que justifica descartarlo frente a los modelos regularizados.

**Variables con mayor impacto:** El análisis de coeficientes confirma que las **horas de estudio semanal**, la **nota anterior** y la **tasa de asistencia** son los principales impulsores positivos de la calificación, mientras que un mayor **nivel de dificultad** reduce la nota esperada.

El modelo ganador se reentrenó con el total de los datos y se guardó en `modelos/modelo_regresion.pkl`.

| Dispersión: Valores Reales vs. Predichos | Importancia de Características (Regresión) |
| :---: | :---: |
| ![Regresión Lineal](figuras/03_RegresiónLineal.png) | ![Características Importantes](figuras/04_CaracterisiticasImportantes.png) |

## 🛠️ 7. Modelado de Clasificación

En este bloque buscamos clasificar si un alumno aprobará (`1`) o suspenderá (`0`). Como casi 9 de cada 10 estudiantes aprueban (89,8%), se aplicaron dos decisiones clave:
1. **Partición estratificada 80/20 (`stratify=y`):** Garantiza que tanto el conjunto de entrenamiento como el de prueba mantengan exactamente esa misma proporción del 90% / 10%.
2. **Evaluación con métricas ponderadas (`weighted`) y balanceo de clases:** En escenarios desbalanceados, fijarse solo en el porcentaje total de aciertos (*Accuracy*) puede ser engañoso (basta con predecir siempre "aprobado" para acertar el 90%). Por eso comparamos modelos estándar frente a una versión con pesos equilibrados (`Balanced L2`) y analizamos la **matriz de confusión** para ver cuántos suspensos reales logra detectar el modelo.

### Resultados obtenidos
| Modelo | Train Accuracy | Train Precision (Weighted) | Train Recall (Weighted) | Train F1 (Weighted) | Test Accuracy | Test Precision (Weighted) | Test Recall (Weighted) | Test F1 (Weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic (L2 - Ridge)** | 0.91 | 0.90 | 0.91 | 0.87 | **0.91** | **0.92** | **0.91** | **0.88** |
| **Logistic (L1 - Lasso)** | 0.90 | 0.81 | 0.90 | 0.85 | 0.90 | 0.81 | 0.90 | 0.85 |
| **Logistic (ElasticNet)** | 0.90 | 0.81 | 0.90 | 0.85 | 0.90 | 0.81 | 0.90 | 0.85 |
| **Logistic (Balanced L2)** | 0.76 | 0.90 | 0.76 | 0.80 | 0.70 | 0.87 | 0.70 | 0.76 |
| **RandomForest** | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 | 0.92 | 0.91 | 0.88 |

`Logistic (L2 - Ridge)` logra un **91% de exactitud** y un **F1 ponderado de 0.88** en prueba sin sobreajustar (valores prácticamente idénticos en *train* y *test*), frente a `RandomForest` que memoriza el entrenamiento (`1.00` en *train*). Por su parte, la variante `Balanced L2` sacrifica exactitud global (`0.70`) a cambio de identificar a muchos más alumnos en riesgo de suspender, una alternativa muy útil si el centro educativo prefiere intervenir de forma preventiva aunque genere algún falso aviso.

**Variables con mayor peso:** Al igual que en regresión, la `nota_anterior`, las `horas_estudio_semanal` y la `tasa_asistencia` lideran la probabilidad de aprobar.

El modelo ganador se reentrenó y exportó en `modelos/modelo_clasificacion.pkl`.

| Matriz de Confusión | Importancia de Características (Clasificación) |
| :---: | :---: |
| ![Matriz de Confusión](figuras/05_MatrixdeConfusión.png) | ![Características Regresión Logística](figuras/06_CaracteristicasenlaRegrasiónL.png) |

## 🎯 8. Conclusiones

**Impacto directo de los hábitos observables en el rendimiento:**
   - Los resultados demuestran que el esfuerzo semanal (`horas_estudio_semanal`), la constancia (`tasa_asistencia`) y la base académica previa (`nota_anterior`) son los factores que más determinan tanto la nota numérica como la probabilidad de aprobar. Por el contrario, variables demográficas como la edad apenas tienen incidencia.

**Complementariedad de ambos modelos para la gestión educativa:**
   - **Modelo de Regresión (`MAE = 5.84` puntos):** Permite simular escenarios de mejora (por ejemplo, estimar cuántos puntos puede subir un estudiante si aumenta sus horas de estudio semanales o su asistencia a clase).
   - **Modelo de Clasificación (`Accuracy = 91%`, `F1 = 0.88`):** Actúa como un sistema de alerta temprana para detectar perfiles en riesgo de suspender antes de la evaluación final y priorizar la asignación de tutores o clases de refuerzo.

**Importancia de elegir modelos sencillos frente a algoritmos complejos en muestras medianas:**
   - Con 1.000 registros y relaciones mayoritariamente lineales entre hábitos y calificaciones, los modelos lineales regularizados (`Lasso` y `Ridge`) superan en capacidad de generalización a algoritmos más complejos como `Random Forest`, evitando el sobreajuste y ofreciendo coeficientes directamente interpretables para el equipo docente.

 ## 🤝 Contribuciones

 Las contribuciones, sugerencias y mejoras son bienvenidas. 
 
 ## 👤 Autor
 
 Carlos A. Ferrer Mendoza — Ingeniero Electrónico | MBA y Alumno del Máster en Data & Analytics (ThePower Business School).
 www.linkedin.com/in/carlos-ferrer-mendoza-835294292