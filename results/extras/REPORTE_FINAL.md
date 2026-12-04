# Evaluación de extensiones para embeddings de imágenes

CosFace y ablación del head y la dimensión · Resultados finales

## 1. Objetivo y diseño experimental

Se implementaron dos extensiones al modelo de embeddings del taller: CosFace como alternativa a ArcFace, y una ablación de la dimensión y del head. Se busca identificar si las modificaciones afectan la recuperación y verificación de identidades, no únicamente la exactitud de clasificación. Se realizaron 20 entrenamientos: diez por dataset. ArcFace y CosFace se compararon con semillas 0, 1 y 2; las cuatro ablaciones se evaluaron con semilla 0. La partición se mantuvo fija (split_seed=0).

La CNN pequeña se entrena desde cero, aunque el YAML incluye pretrained=true; esa bandera no activa pesos preentrenados en small_cnn. El backbone genera 128 características, el MLP original proyecta a 512 unidades con BatchNorm y ReLU y luego a la dimensión final. Los embeddings se normalizan en L2. Se utilizó AdamW, tasa inicial 0.001, weight decay 0.0005 y recocido coseno. Sintético: 15 épocas, batch 64, imágenes 32×32; Fashion-MNIST: 8 épocas, batch 128, imágenes 28×28.

El sintético contiene 200 identidades y 4,000 imágenes: 160 identidades para entrenamiento/validación y 40 para prueba (400 queries). Fashion-MNIST usa ocho categorías para entrenamiento/validación y las categorías 8 y 9 (bolso y botín) para prueba, con 7,000 queries y 7,000 imágenes de galería. Por tanto, Fashion-MNIST mide recuperación entre dos categorías no vistas, no reidentificación de prendas individuales. La mejor época se elige por exactitud de validación y, en empate, menor pérdida; la prueba se evalúa una vez por corrida.

## 2. Funciones de pérdida y evaluación

ArcFace aplica al logit de la clase correcta s·cos(θ+m); CosFace aplica s·(cos θ−m). En ambos casos los logits de clases no objetivo permanecen sin margen y se aplica entropía cruzada. Se fijó s=30, m=0.40 para ArcFace y m=0.35 para CosFace. Estos márgenes no son equivalentes matemáticamente; se comparan configuraciones específicas, no las pérdidas óptimamente calibradas. Los centros de clase se entrenan junto con la red y se descartan en inferencia.

Recall@1 y Recall@5 miden si hay al menos una imagen relevante entre los primeros uno o cinco vecinos. mAP promedia la precisión acumulada en las posiciones relevantes y mide el ordenamiento global. TAR@FAR=1% mide la proporción de pares positivos por encima de un umbral que deja aproximadamente 1% de pares negativos por encima; el evaluador utiliza queries y una submuestra fija de hasta 3,000 imágenes. El umbral se estima en prueba para caracterizar la curva, no para demostrar calibración operativa independiente. La exactitud de validación usa identidades conocidas y no sustituye las métricas open-set.

## 3.1 Comparación de pérdidas — Sintético

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9667 ± 0.0063 | 0.9975 ± 0.0025 | 0.7990 ± 0.0075 | 0.7230 ± 0.0160 |
| CosFace 64 | 0.9617 ± 0.0153 | 0.9950 ± 0.0025 | 0.7833 ± 0.0081 | 0.7072 ± 0.0006 |

En el sintético ArcFace supera en promedio a CosFace en las cuatro métricas; el mAP mejora 1.57 puntos porcentuales y el TAR 1.57 pp. CosFace es más estable en TAR, pero esa estabilidad ocurre en un nivel inferior. El Recall@1 cambia de ganador según la semilla.

## 3.2 Comparación de pérdidas — Fashion-MNIST

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9933 ± 0.0014 | 0.9975 ± 0.0008 | 0.9635 ± 0.0103 | 0.6628 ± 0.0855 |
| CosFace 64 | 0.9947 ± 0.0006 | 0.9972 ± 0.0004 | 0.8993 ± 0.0234 | 0.4233 ± 0.0664 |

En Fashion-MNIST CosFace gana Recall@1 en las tres semillas por diferencias pequeñas, pero ArcFace gana mAP y TAR en las tres. La ventaja media de ArcFace es de 6.42 pp en mAP y 23.94 pp en TAR. El mayor contraste se encuentra en verificación: un vecino correcto puede coexistir con muchos pares negativos de alta similitud o positivos dispersos. El patrón es compatible con una geometría menos favorable de CosFace en esta configuración; no se midieron directamente las distribuciones de similitud para confirmar el mecanismo.

## 3.3 Estabilidad y curvas

La comparación pareada conserva el mismo split y usa las mismas semillas para ambos modelos. La desviación estándar muestral describe la dispersión entre tres realizaciones; no mide incertidumbre sobre nuevas identidades. La superioridad en mAP es consistente en las seis comparaciones pareadas de ambos datasets, pero tres semillas por dataset no permiten una inferencia estadística fuerte. No se afirma significancia. Las semillas tampoco garantizan idéntico orden de lotes o augmentations cuando cambia el consumo de números aleatorios.

![comparacion_mAP.png](comparacion_mAP.png)

![comparacion_tar.png](comparacion_tar.png)

En Fashion-MNIST todas las corridas seleccionaron la época 8. Las curvas de pérdida deben interpretarse dentro de cada función objetivo, porque su escala depende del margen. Las curvas permiten observar el progreso de la optimización, pero no prueban por sí mismas que se alcanzó convergencia ni que no exista sobreajuste a identidades de entrenamiento. Una mayor exactitud de validación no asegura una mejor separación de las identidades nuevas.

![fashion_mnist/fashion_mnist_val_acc.png](fashion_mnist/fashion_mnist_val_acc.png)

![fashion_mnist/fashion_mnist_loss.png](fashion_mnist/fashion_mnist_loss.png)

![fashion_mnist/fashion_mnist_val_loss.png](fashion_mnist/fashion_mnist_val_loss.png)

## 4. Ablación de dimensión y head

Se mantiene ArcFace y semilla 0 para comparar 32, 64, 128 y 256 dimensiones con MLP. También se evalúa una proyección lineal a 64 dimensiones. Se reporta el modelo CosFace de semilla 0 como referencia adicional.

Sintético

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9725 | 1.0000 | 0.7993 | 0.7317 |
| CosFace 64 | 0.9750 | 0.9975 | 0.7926 | 0.7067 |
| ArcFace 32 | 0.9300 | 0.9975 | 0.7182 | 0.6039 |
| ArcFace 128 | 0.9650 | 1.0000 | 0.8297 | 0.7544 |
| ArcFace 256 | 0.9825 | 0.9950 | 0.8250 | 0.7700 |
| Head lineal 64 | 0.9800 | 0.9975 | 0.7695 | 0.6833 |

Fashion-MNIST

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9917 | 0.9966 | 0.9642 | 0.6491 |
| CosFace 64 | 0.9951 | 0.9969 | 0.9218 | 0.4950 |
| ArcFace 32 | 0.9923 | 0.9974 | 0.9691 | 0.6946 |
| ArcFace 128 | 0.9861 | 0.9937 | 0.9642 | 0.6810 |
| ArcFace 256 | 0.9954 | 0.9984 | 0.9724 | 0.7908 |
| Head lineal 64 | 0.9964 | 0.9990 | 0.9713 | 0.6829 |

![ablacion_dimensiones.png](ablacion_dimensiones.png)

En el sintético, 32 dimensiones reducen mAP 8.11 pp y TAR 12.78 pp frente a 64. Con 128 se logra el máximo mAP (0.8297), mientras 256 mejora el TAR hasta 0.7700. En Fashion-MNIST 32 dimensiones no muestran ese deterioro: mAP aumenta 0.49 pp y TAR 4.55 pp; 128 apenas cambia mAP, mientras 256 consigue el mayor mAP y TAR. La dimensionalidad no presenta un efecto monótono universal. La dificultad y diversidad de identidades podrían contribuir a estas diferencias, pero no se aislaron experimentalmente.

Con float32, 32, 64, 128 y 256 dimensiones requieren respectivamente 128, 256, 512 y 1,024 bytes por vector, sin metadatos. Para un millón de embeddings son 128, 256, 512 y 1,024 MB decimales. El costo de comparar por producto punto también crece con la dimensión; no se midió latencia. La proyección de 128 a 256 no añade información de entrada por sí misma, pero puede modificar cómo se organiza el espacio aprendido.

![ablacion_head.png](ablacion_head.png)

El MLP de 64 dimensiones tiene 99,904 parámetros entrenables (incluyendo BatchNorm); el head lineal tiene 8,256, una reducción de aproximadamente 91.7% en el head, no en toda la red. En el sintético el lineal gana 0.75 pp en Recall@1, pero pierde 2.98 pp de mAP y 4.83 pp de TAR. En Fashion-MNIST mejora las cuatro métricas frente al MLP de 64 dimensiones: mAP +0.71 pp y TAR +3.38 pp. Esto muestra que la complejidad del head no aporta de forma uniforme; con solo una semilla no es posible atribuir con certeza causal la diferencia observada a la arquitectura.

## 5. Conclusiones y limitaciones

ArcFace es la opción más sólida de las configuraciones probadas cuando el objetivo es recuperación global y verificación, especialmente en Fashion-MNIST. CosFace conserva un excelente Recall@1, por lo que sería incorrecto calificarlo como un modelo que no funciona. Su margen podría ajustarse mediante validación específica open-set en un estudio posterior.

En el sintético 128 dimensiones ofrece un equilibrio atractivo si interesa mAP y almacenamiento; 256 es preferible si se prioriza el TAR observado. En Fashion-MNIST 256 obtiene las mejores métricas globales, aunque el head lineal de 64 es competitivo y mucho más compacto. La dimensión y el head deben seleccionarse conforme al objetivo, recursos y protocolo de evaluación. Estas recomendaciones son retrospectivas: no constituyen una selección validada en un conjunto de prueba independiente.

Las ablaciones se ejecutaron con una sola semilla y no se cuantificó su variabilidad. Solo se probó un margen por pérdida, un backbone, una partición y un presupuesto de entrenamiento por dataset. Fashion-MNIST tiene únicamente dos categorías de prueba, por lo que sus métricas no son directamente comparables en dificultad con las 40 identidades sintéticas. No se midieron tiempos de inferencia, distribuciones de similitud ni generalización a otras particiones. En una siguiente etapa sería útil repetir las ablaciones, calibrar márgenes en validación y reservar una prueba final independiente.


