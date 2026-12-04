# Puntos extra: CosFace y ablación

## Preparación (desde la raíz del repositorio)

```powershell
python -m pip install -e .
python -m pip install matplotlib
python -m pytest -q
python scripts/make_synthetic.py
python scripts/export_fashion_mnist.py
```

No regenerar datos si ya están completos y corresponden a los usados por el equipo. El sintético común tiene 200 identidades y 20 imágenes por identidad; Fashion-MNIST completo tiene 70 000 imágenes (7 000 por clase). No usar un subconjunto para comparar con los resultados existentes.

## Diseño experimental

| Nombre | Pérdida | Dimensión | Head |
|---|---|---:|---|
| arcface64 | ArcFace | 64 | MLP original |
| cosface64 | CosFace | 64 | MLP original |
| arcface32 | ArcFace | 32 | MLP original |
| arcface128 | ArcFace | 128 | MLP original |
| arcface256 | ArcFace | 256 | MLP original |
| linear64 | ArcFace | 64 | Lineal |

Se mantienen los YAML originales, el backbone, las augmentations y las métricas. CosFace usa m=0.35 y s=30; ArcFace usa m=0.4 y s=30. Los márgenes tienen distinta interpretación y no se pretende que sean equivalentes. No se ajustan con los resultados de prueba. Se fija split_seed=0 para conservar la misma partición al variar la semilla del entrenamiento; el comportamiento original se conserva cuando split_seed no se especifica.

## Primera corrida

```powershell
python scripts/run_extras.py --dataset synthetic --seeds 0
python scripts/run_extras.py --dataset fashion_mnist --seeds 0
python scripts/report_extras.py
```

Los experimentos se guardan en runs_extras/dataset/experimento/seed_N/. El reporte se escribe en results_extras/. No usar report_results.py para estos extras. No se sobrescribe results/.

## Variabilidad entre corridas

Para comparar CosFace y ArcFace con tres semillas, conservando la partición:

```powershell
python scripts/run_extras.py --dataset synthetic --experiments arcface64 cosface64 --seeds 0 1 2
python scripts/run_extras.py --dataset fashion_mnist --experiments arcface64 cosface64 --seeds 0 1 2
python scripts/report_extras.py
```

Para repetir también las ablaciones, omitir --experiments. Se omiten automáticamente corridas terminadas. Para repetir una corrida ya terminada, mover su carpeta fuera de runs_extras antes de ejecutar. Se puede agregar --device cuda si PyTorch reconoce una GPU; por defecto se detecta automáticamente. --workers 0 es el valor predeterminado del lanzador, compatible con Windows.

## Resultados

- metrics_by_seed.csv: métricas por corrida.
- summary.csv: media y desviación estándar muestral; vacía si solo hay una corrida.
- paired_deltas.csv: diferencia respecto a ArcFace64 con la misma semilla.
- PNG: curvas de pérdida de entrenamiento, pérdida de validación y exactitud de validación de la semilla 0.

Comparar Recall@1, Recall@5, mAP y TAR@FAR=1e-2. Las pérdidas de CosFace y ArcFace no son directamente equivalentes; usar las métricas de prueba y la estabilidad de las diferencias pareadas para interpretar los resultados. Tres semillas ofrecen evidencia descriptiva, no una prueba concluyente de significancia. Reportar también los experimentos que empeoren. No elegir hiperparámetros según prueba.

El evaluador original construye matrices cuadráticas: Fashion-MNIST completo puede requerir varios GB de RAM, además del tiempo de entrenamiento. No reducir los datos silenciosamente para solucionar problemas de memoria.

## Validación de implementación

37 pruebas unitarias aprobadas (30 originales y 7 nuevas). Se ejecutaron dos pruebas de integración de una época sobre un sintético pequeño independiente (CosFace y head lineal); no son resultados del proyecto. Los entrenamientos completos de ambos datasets aún están pendientes. Los resultados originales de los compañeros permanecen intactos.
