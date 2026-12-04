# Experimentos adicionales: dataset sintético

## Metodología

Se utilizó el conjunto sintético de 4,000 imágenes y 200 identidades. La partición contiene 2,880 imágenes de entrenamiento y 320 de validación correspondientes a 160 identidades; las 40 identidades restantes se distribuyen en una galería de 400 imágenes y 400 consultas. Se mantuvo la partición fija y se entrenó durante 15 épocas con `small_cnn`. Las configuraciones exactas de cada corrida se conservan en `raw_runs/`.

Para comparar ArcFace (margen 0.4) y CosFace (margen 0.35), se mantuvo el head original y la dimensión de 64, con semillas 0, 1 y 2. Para la ablación se modificó únicamente la dimensión (32, 128, 256) o la estructura del head (lineal, dimensión 64), usando ArcFace y semilla 0. La selección de la mejor época se hizo con validación; las métricas de prueba se calcularon al finalizar cada corrida.

## CosFace vs. ArcFace

Media ± desviación estándar muestral de tres semillas:

| Métrica | ArcFace | CosFace |
|---|---:|---:|
| Recall@1 | 0.9667 ± 0.0063 | 0.9617 ± 0.0153 |
| Recall@5 | 0.9975 ± 0.0025 | 0.9950 ± 0.0025 |
| mAP | 0.7990 ± 0.0075 | 0.7833 ± 0.0081 |
| TAR@FAR=1% | 0.7230 ± 0.0160 | 0.7072 ± 0.0006 |

ArcFace obtuvo un mAP superior en las tres corridas, con una ventaja promedio de 1.57 puntos porcentuales. CosFace mostró menor dispersión en TAR@FAR, aunque su promedio fue inferior. Las diferencias en Recall@1 cambiaron de signo entre semillas. Con tres corridas el análisis es descriptivo y no permite establecer significancia estadística. Los resultados corresponden a los márgenes elegidos, no a una búsqueda exhaustiva de hiperparámetros.

## Ablación (semilla 0)

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---:|---:|---:|---:|
| ArcFace 32 | 0.9300 | 0.9975 | 0.7182 | 0.6039 |
| ArcFace 64 | 0.9725 | 1.0000 | 0.7993 | 0.7317 |
| ArcFace 128 | 0.9650 | 1.0000 | 0.8297 | 0.7544 |
| ArcFace 256 | 0.9825 | 0.9950 | 0.8250 | 0.7700 |
| Head lineal 64 | 0.9800 | 0.9975 | 0.7695 | 0.6833 |

Reducir la dimensión a 32 deterioró especialmente la verificación. La dimensión 128 obtuvo el mayor mAP, mientras que 256 alcanzó el mayor TAR. El head lineal mejoró Recall@1, pero redujo el mAP y TAR respecto al head original. Estas observaciones son preliminares, ya que las variantes se evaluaron con una sola semilla. No se selecciona un modelo definitivo con base en la prueba.

## Curvas de entrenamiento

![Pérdida de entrenamiento](synthetic_loss.png)

![Pérdida de validación](synthetic_val_loss.png)

![Accuracy de validación](synthetic_val_acc.png)

Las pérdidas de ArcFace y CosFace no son directamente equivalentes. Las curvas muestran la evolución de cada objetivo, no una comparación absoluta de calidad de embeddings.

## Archivos

- `metrics_by_seed.csv`: métricas de prueba de las diez corridas.
- `summary.csv`: medias y desviaciones estándar; una desviación vacía indica una sola corrida.
- `paired_deltas.csv`: diferencias respecto a ArcFace 64 con la misma semilla.
- `raw_runs/`: configuraciones, métricas por época y resultados de prueba originales, sin pesos.

Los resultados se generaron con `scripts/report_extras.py` a partir de las corridas del sintético. Fashion-MNIST se documentará por separado.
