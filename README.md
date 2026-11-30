# Laboratorio: Perceptrón Multicapa (MLP) - Telco Customer Churn

## 1. Datos Generales
- **Curso:** Sistemas Inteligentes (Unidad III)
- **Estudiante:** Daniela Llacsa Llamoca
- **Dataset:** Telco Customer Churn (`data/customer_churn.csv`)

## 2. Descripción del Proyecto y Estructura
Implementación de un Perceptrón Multicapa (`MLPClassifier`) en Python con Scikit-Learn, pruebas unitarias con `pytest` e integración continua mediante GitHub Actions.

## 3. Resultados del Modelo Base
- **Arquitectura:** `(16, 8)` | **Activación:** `relu` | **Iteraciones máximas:** `500`
- **Accuracy obtenido:** `0.7875`
- **Tiempo de entrenamiento:** `1.0318 s`

## 4. Reto MIT: Comparación de Arquitecturas

| Arquitectura (`hidden_layer_sizes`) | Capas ocultas | Total neuronas ocultas | Accuracy | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: |
| `(8,)` | 1 | 8 | *Pega tu valor* | *Pega tu valor* |
| `(16, 8)` | 2 | 24 | `0.7875` | `1.0318` |
| `(32, 16, 8)` | 3 | 56 | *Pega tu valor* | *Pega tu valor* |

**Justificación para producción:**
*(Elige la arquitectura que mejor equilibrio te dio. Ejemplo: Se elige `(16, 8)` porque mantiene una precisión competitiva frente a `(32, 16, 8)` con menor complejidad computacional, menor tiempo de entrenamiento y menor riesgo de sobreajuste en comparación con redes más profundas.)*

## 5. Respuestas a las Preguntas de Análisis

1. **¿Qué diferencia existe entre un perceptrón simple y un multicapa?**
   El perceptrón simple tiene una sola capa de salida y solo resuelve problemas linealmente separables; el perceptrón multicapa (MLP) incorpora una o más capas ocultas y funciones de activación no lineales para aprender relaciones complejas.
2. **¿Qué función cumplen las capas ocultas?**
   Extraen, combinan y transforman características intermedias de los datos de entrada para construir representaciones que faciliten la clasificación en la capa de salida.
3. **¿Por qué se utiliza ReLU?**
   Porque es computacionalmente eficiente (`max(0, x)`), introduce no linealidad y reduce el problema del desvanecimiento del gradiente durante el entrenamiento.
4. **¿Qué ocurre si aumentamos el número de neuronas?**
   Aumenta la capacidad de aprendizaje del modelo para capturar patrones complejos, pero también incrementa el costo computacional y el riesgo de *overfitting*.
5. **¿Qué es el overfitting?**
   Es el sobreajuste en el que el modelo memoriza los datos de entrenamiento (incluido el ruido) y pierde capacidad de generalización ante datos nuevos en prueba.
6. **¿Por qué se utiliza `stratify=y`?**
   Para conservar en los conjuntos de entrenamiento y prueba exactamente la misma proporción de clases de la variable objetivo (`Churn`), evitando sesgos por desbalanceo de clases.