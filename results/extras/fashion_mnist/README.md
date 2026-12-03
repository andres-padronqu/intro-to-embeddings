# Fashion-MNIST — experimentos adicionales

Diez corridas completas. ArcFace y CosFace se evaluaron con tres semillas; las ablaciones con semilla 0.

## Comparación por semillas

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9933 ± 0.0014 | 0.9975 ± 0.0008 | 0.9635 ± 0.0103 | 0.6628 ± 0.0855 |
| CosFace 64 | 0.9947 ± 0.0006 | 0.9972 ± 0.0004 | 0.8993 ± 0.0234 | 0.4233 ± 0.0664 |

## Ablaciones (semilla 0)

| Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
| --- | --- | --- | --- | --- |
| ArcFace 64 | 0.9917 | 0.9966 | 0.9642 | 0.6491 |
| CosFace 64 | 0.9951 | 0.9969 | 0.9218 | 0.4950 |
| ArcFace 32 | 0.9923 | 0.9974 | 0.9691 | 0.6946 |
| ArcFace 128 | 0.9861 | 0.9937 | 0.9642 | 0.6810 |
| ArcFace 256 | 0.9954 | 0.9984 | 0.9724 | 0.7908 |
| Head lineal 64 | 0.9964 | 0.9990 | 0.9713 | 0.6829 |

ArcFace supera a CosFace en mAP y TAR en las tres semillas, pese a la pequeña ventaja de CosFace en Recall@1. La dimensión 256 mejora las métricas globales; el head lineal mejora las cuatro métricas frente al MLP de 64 en esta corrida. Las ablaciones no se replicaron. Ver [reporte final](../REPORTE_FINAL.md).

## Curvas

![loss](fashion_mnist_loss.png)

![val_loss](fashion_mnist_val_loss.png)

![val_acc](fashion_mnist_val_acc.png)
