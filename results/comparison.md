| Dataset | Método | R@1 | R@5 | mAP | TAR@FAR=1e-2 |
|---|---|---|---|---|---|
| synthetic | Píxeles crudos | 0.798 | 0.915 | 0.361 | 0.242 |
| synthetic | ArcFace · small_cnn (época 14) | 0.978 | 0.998 | 0.809 | 0.736 |
| synthetic | Diferencia (modelo − píxeles) | 0.180 | 0.083 | 0.448 | 0.494 |
| fashion_mnist | Píxeles crudos | 0.999 | 1.000 | 0.843 | 0.344 |
| fashion_mnist | ArcFace · small_cnn (época 8) | 0.992 | 0.998 | 0.973 | 0.737 |
| fashion_mnist | Diferencia (modelo − píxeles) | -0.007 | -0.002 | 0.130 | 0.393 |
