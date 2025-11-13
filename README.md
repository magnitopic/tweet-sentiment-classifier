# Clasificador de sentimientos de Tweets

Proyecto que explora un dataset de Tweets y determina si es un mensaje positivo, negativo o neutro sobre productos.

## Data

El dataset de tweets de este proyecto está sacado de **Kaggel**.

Dataset usado: [Brand Sentiment Analysis Dataset (Twitter)](https://www.kaggle.com/datasets/tusharpaul2001/brand-sentiment-analysis-dataset)

## Entorno e instalación

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar programa

Ejecutar el programa de `dowload_dataset.py` inicialmente para descargar el dataset. El programa retorna el path donde se han guardado los ficheros.

```bash
python src/dowload_dataset.py
```

Una vez tenemos los datos descargados tenemos dos programas que ejecutar:

- `preprocess_tweets.py`: Limpia los datos y entrena el modelo. Genera dos ficheros:
  - `tweets_processed.csv`: El CSV con los pesos que se da a cada palabra
  - `tfidf_vectorizer.pkl`: Los filtros vectorizados, luego necesatios para el entrenamiento
- `logistic_regression.py`: El programa que entrena y crea las predicciones, mide el accierto que tiene la predicción

## Resultados

Nuestro programa consigue un porcentaje de acierto diferente dependiendo de la emoción que se detecta:

| Tipo de emoción | Precision |
| :-------------- | :-------: |
| Negative        |   45.8%   |
| Neutral         |   89.4%   |
| Positive        |    70%    |

### Por que estos porcentajes?

Nos puede parecer que los porcentajes de acierto son bajos. En este caso no tiene que ver con el modelo y algoritmo que se está usando para realizar las predicciones, sino con los datos que se están usando.

Solo el 6% de los datos que hemos usado son negativos mientras que el 31% es neutro y 63% restante es positivo, esto significa que nuestro modelo penaliza mucho cuando hay un valor nevativo lo cual da falsos nevagitos.

Este fallo tiene varias soluciones posibles para valancear el dataset:

1. **Añadir más datos reales al dataset:** haciendo un uso de la API de Twitter se podrían recoger más datos que los que se nos presenta en el dataset y expandir el numero de datos para neutro y positivo.
2. **Sitetizar datos:** hay librerias que nos permiten generar datos sintetizados.
