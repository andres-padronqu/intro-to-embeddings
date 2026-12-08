# Embeddings para imágenes: aprendizaje open-set

**Seminario de Métodos Analíticos de la Empresa — Maestría en Ciencia de Datos, ITAM (2026).**

## Descripción del proyecto

Este proyecto estudia el aprendizaje de representaciones vectoriales de imágenes mediante redes neuronales y funciones de pérdida con margen angular. El objetivo es evaluar la capacidad de los embeddings para recuperar y verificar imágenes de identidades no observadas durante el entrenamiento (*open-set*).

El trabajo parte del [repositorio original de Felipe Gerard](https://github.com/felipegerard/intro-to-embeddings). Se implementó el pipeline de datos, se incorporó Fashion-MNIST como segundo dataset y se realizaron experimentos con ArcFace, CosFace y distintas configuraciones de dimensionalidad y arquitectura.

### Material del proyecto

- [Presentación final del proyecto](https://docs.google.com/presentation/d/1Cnn_0b3c-HPaMt_09tQ5PY0LWtvFnzCo4LPm3-MZIuk/edit?usp=sharing)
- [Repositorio original del ejercicio](https://github.com/felipegerard/intro-to-embeddings)
- [Resultados principales](results/comparison.md)
- [Reporte de experimentos adicionales](results/extras/REPORTE_FINAL.md)
- [Análisis exploratorio de Synthetic Glyphs](notebooks/01_EDA_synthetic.ipynb)
- [Análisis exploratorio de Fashion-MNIST](notebooks/02_EDA_fashion_mnist.ipynb)

---

## Contenido

1. [Datasets y diseño experimental](#1-datasets-y-diseño-experimental)
2. [Pipeline de datos](#2-pipeline-de-datos)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Instalación](#4-instalación)
5. [Preparación de los datos](#5-preparación-de-los-datos)
6. [Baseline y entrenamiento](#6-baseline-y-entrenamiento)
7. [Resultados principales](#7-resultados-principales)
8. [Experimentos adicionales](#8-experimentos-adicionales)
9. [Resultados no esperados y dificultades](#9-resultados-no-esperados-y-dificultades)
10. [Reproducibilidad y validación](#10-reproducibilidad-y-validación)
11. [Conclusiones](#11-conclusiones)
12. [Limitaciones y trabajo futuro](#12-limitaciones-y-trabajo-futuro)
13. [Referencias](#13-referencias)

---

## 1. Datasets y diseño experimental

Se utilizaron dos datasets con características diferentes para evaluar la capacidad de generalización de los modelos.

| Dataset | Imágenes | Identidades | Entrenamiento | Validación | Galería | Queries |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic Glyphs | 4,000 | 200 | 2,880 | 320 | 400 | 400 |
| Fashion-MNIST | 70,000 | 10 | 50,400 | 5,600 | 7,000 | 7,000 |
| **Total** | **74,000** | — | **53,280** | **5,920** | **7,400** | **7,400** |

### 1.1. Synthetic Glyphs

Dataset sintético compuesto por 200 glifos con 20 imágenes por identidad, de 32 × 32 píxeles.

Las imágenes presentan variaciones de:

- Rotación.
- Escala.
- Desplazamiento.
- Grosor de los trazos.
- Ruido.

Estas transformaciones permiten generar diferentes observaciones de una misma identidad.

La partición utilizada fue:

| Partición | Identidades | Imágenes |
|---|---:|---:|
| Entrenamiento | 160 | 2,880 |
| Validación | 160 | 320 |
| Galería | 40 | 400 |
| Queries | 40 | 400 |

Las identidades de entrenamiento y validación son las mismas, pero las imágenes son diferentes.

Las 40 identidades utilizadas durante la evaluación no aparecen durante el entrenamiento.

Se conservaron los parámetros originales del generador sintético para garantizar la comparabilidad con los demás equipos.

### 1.2. Fashion-MNIST

Fashion-MNIST es un dataset compuesto por 70,000 imágenes en escala de grises de 28 × 28 píxeles, distribuidas en 10 categorías de prendas y accesorios.

Cada categoría contiene 7,000 imágenes.

Para construir el protocolo open-set, se combinaron las particiones originales de entrenamiento y prueba de Fashion-MNIST y posteriormente se realizó una nueva separación por identidad.

| ID | Categoría | Partición |
|---|---|---|
| 0 | T-shirt/top | Entrenamiento y validación |
| 1 | Trouser | Entrenamiento y validación |
| 2 | Pullover | Entrenamiento y validación |
| 3 | Dress | Entrenamiento y validación |
| 4 | Coat | Entrenamiento y validación |
| 5 | Sandal | Entrenamiento y validación |
| 6 | Shirt | Entrenamiento y validación |
| 7 | Sneaker | Entrenamiento y validación |
| 8 | Bag | Prueba |
| 9 | Ankle boot | Prueba |

La partición final fue:

| Partición | Identidades | Imágenes |
|---|---:|---:|
| Entrenamiento | 8 | 50,400 |
| Validación | 8 | 5,600 |
| Galería | 2 | 7,000 |
| Queries | 2 | 7,000 |

En este dataset, las identidades corresponden a categorías de prendas y no a prendas individuales.

### 1.3. Protocolo open-set

A diferencia de un problema tradicional de clasificación, el modelo debe aprender una representación que pueda generalizar a identidades que no fueron observadas durante el entrenamiento.

```mermaid
flowchart TD
    A[Dataset completo] --> B[Identidades conocidas]
    A --> C[Identidades desconocidas]
    B --> D[Entrenamiento]
    B --> E[Validación]
    C --> F[Galería]
    C --> G[Queries]
    D --> H[Entrenamiento del modelo]
    E --> I[Selección del checkpoint]
    H --> I
    I --> J[Extracción de embeddings]
    F --> J
    G --> J
    J --> K[Evaluación mediante similitud coseno]
```

El conjunto de validación se utiliza para seleccionar el mejor checkpoint, mientras que las identidades desconocidas se reservan para la evaluación final.

---

## 2. Pipeline de datos

Las imágenes se organizan siguiendo una estructura de carpetas por identidad:

```text
data/<dataset>/<identidad>/<imagen>.png
```

Por ejemplo:

```text
data/
└── fashion_mnist/
    ├── 0/
    │   ├── 00000.png
    │   ├── 00001.png
    │   └── ...
    ├── 1/
    ├── ...
    └── 9/
```

El pipeline implementado en `src/embeddings/data.py` contiene tres componentes principales.

### 2.1. `make_open_set_split()`

Construye las particiones de entrenamiento, validación, galería y queries.

La función permite:

- Separar identidades conocidas y desconocidas.
- Especificar explícitamente las identidades de prueba.
- Controlar las proporciones de validación y galería.
- Excluir identidades con un número insuficiente de imágenes.
- Reproducir las particiones mediante semillas.
- Evitar que una imagen aparezca en más de una partición.

El diseño garantiza que:

- Las identidades de prueba no aparecen en entrenamiento ni validación.
- Las identidades de validación pertenecen al conjunto de entrenamiento.
- Galería y queries comparten identidades, pero no imágenes.
- Las imágenes de las cuatro particiones son disjuntas.
- Modificar la proporción de validación no altera la partición de prueba.

### 2.2. `IdentityImageDataset`

Implementa una clase compatible con `torch.utils.data.Dataset`, encargada de:

- Cargar las imágenes mediante PIL.
- Convertirlas a escala de grises o RGB.
- Aplicar las transformaciones correspondientes.
- Asignar etiquetas enteras consecutivas a las identidades.
- Exponer los atributos `paths`, `identities` y `num_classes`.

Esto permite integrar los datasets con los DataLoaders de PyTorch y con el protocolo de evaluación.

### 2.3. `build_transforms()`

Define las transformaciones aplicadas a las imágenes.

| Transformación | Entrenamiento | Evaluación |
|---|---|---|
| Resize | Sí | Sí |
| Rotación aleatoria | Sí | No |
| Desplazamiento aleatorio | Sí | No |
| Cambio de escala | Sí | No |
| Conversión a tensor | Sí | Sí |

Durante el entrenamiento se utiliza una transformación afín aleatoria con:

- Rotación de hasta 8 grados.
- Desplazamiento de hasta 5%.
- Escala entre 0.95 y 1.05.

Durante la evaluación se utiliza un preprocesamiento determinista, evitando que las métricas dependan de transformaciones aleatorias.

No se utilizan inversiones horizontales o verticales, ya que podrían modificar las características que definen la identidad de determinados glifos.

Se conserva el protocolo de evaluación del ejercicio original implementado en `src/embeddings/evaluate.py`.

---

## 3. Estructura del repositorio

```text
intro-to-embeddings/
├── configs/
│   ├── synthetic.yaml
│   ├── fashion_mnist.yaml
│   └── mnist.yaml
│
├── data/
│   ├── synthetic/
│   ├── fashion_mnist/
│   └── raw/
│
├── notebooks/
│   ├── 01_EDA_synthetic.ipynb
│   └── 02_EDA_fashion_mnist.ipynb
│
├── scripts/
│   ├── make_synthetic.py
│   ├── export_fashion_mnist.py
│   ├── export_mnist.py
│   ├── smoke_test.py
│   ├── baseline_pixels.py
│   ├── run_train.py
│   ├── report_results.py
│   ├── run_extras.py
│   └── report_extras.py
│
├── src/
│   └── embeddings/
│       ├── config.py
│       ├── data.py
│       ├── evaluate.py
│       ├── losses.py
│       └── train.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_split.py
│   ├── test_model.py
│   ├── test_evaluate.py
│   └── test_extras.py
│
├── results/
│   ├── baseline_synthetic.txt
│   ├── baseline_fashion_mnist.txt
│   ├── comparison.csv
│   ├── comparison.md
│   ├── curves_synthetic.png
│   ├── curves_fashion_mnist.png
│   ├── synthetic/
│   ├── fashion_mnist/
│   └── extras/
│       ├── REPORTE_FINAL.md
│       ├── comparacion_mAP.png
│       ├── comparacion_tar.png
│       ├── ablacion_dimensiones.png
│       ├── ablacion_head.png
│       ├── synthetic/
│       └── fashion_mnist/
│
├── pyproject.toml
├── LICENSE
├── LICENSE-MATERIAL.md
└── README.md
```

La estructura anterior muestra los principales componentes del proyecto.

Los datasets se generan localmente mediante los scripts de preparación de datos. Las nuevas ejecuciones generan carpetas adicionales con checkpoints, configuraciones y métricas.

---

## 4. Instalación

### 4.1. Requisitos

- Python 3.10 o superior.
- PyTorch.
- Torchvision.
- NumPy.
- Matplotlib.
- Pillow.
- PyYAML.
- Jupyter Notebook.
- Pytest.

El proyecto se verificó utilizando Python 3.11.3, PyTorch 2.2.2 y macOS con aceleración MPS.

### 4.2. Clonar el repositorio

```bash
git clone https://github.com/andres-padronqu/intro-to-embeddings.git
cd intro-to-embeddings
```

### 4.3. Crear el ambiente virtual

En macOS o Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4.4. Instalar dependencias

```bash
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest jupyter nbconvert ipykernel
```

### 4.5. Validar el ambiente

Antes de descargar o generar los datos, ejecutar:

```bash
python scripts/smoke_test.py
```

El smoke test comprueba que el modelo puede:

- Realizar el forward pass.
- Calcular la función de pérdida.
- Actualizar sus parámetros mediante backpropagation.
- Generar embeddings normalizados.

Si se desea comprobar un backbone preentrenado:

```bash
python scripts/smoke_test.py --backbone resnet18
```

### 4.6. Ejecutar las pruebas unitarias

```bash
python -m pytest -v
```

Resultado esperado:

```text
37 passed
```

Las pruebas se distribuyen de la siguiente manera:

| Archivo | Pruebas | Componente evaluado |
|---|---:|---|
| `test_split.py` | 14 | Particiones y prevención de fuga de identidades |
| `test_dataset.py` | 7 | Lectura de imágenes, etiquetas y transformaciones |
| `test_model.py` | 6 | Arquitecturas y ArcFace |
| `test_evaluate.py` | 3 | Métricas de evaluación |
| `test_extras.py` | 7 | CosFace, dimensionalidad y arquitectura |
| **Total** | **37** | |

---

## 5. Preparación de los datos

### 5.1. Synthetic Glyphs

```bash
python scripts/make_synthetic.py
```

Este comando genera las 4,000 imágenes del dataset sintético común.

Para garantizar la comparabilidad con el ejercicio original, se deben conservar los argumentos predeterminados del generador y la configuración de datos de `configs/synthetic.yaml`.

### 5.2. Fashion-MNIST

```bash
python scripts/export_fashion_mnist.py
```

El script descarga Fashion-MNIST y exporta las imágenes de las particiones originales de entrenamiento y prueba en una estructura de carpetas por categoría.

La separación open-set se realiza posteriormente mediante `make_open_set_split()`.

### 5.3. Análisis exploratorio de datos

El análisis exploratorio de ambos datasets se encuentra en los siguientes notebooks:

- [EDA — Synthetic Glyphs](notebooks/01_EDA_synthetic.ipynb)
- [EDA — Fashion-MNIST](notebooks/02_EDA_fashion_mnist.ipynb)

Para ejecutarlos, registrar primero el kernel del ambiente virtual:

```bash
python -m ipykernel install --user \
  --name embeddings \
  --display-name "Python (Embeddings)"
```

Abrir Jupyter Notebook:

```bash
python -m jupyter notebook
```

Seleccionar el kernel `Python (Embeddings)` y ejecutar todas las celdas de ambos notebooks.

Alternativamente, pueden ejecutarse directamente desde la terminal:

```bash
mkdir -p notebooks_executed
```

Synthetic Glyphs:

```bash
python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/01_EDA_synthetic.ipynb \
  --ExecutePreprocessor.kernel_name=embeddings \
  --ExecutePreprocessor.timeout=1800 \
  --output-dir=notebooks_executed
```

Fashion-MNIST:

```bash
python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/02_EDA_fashion_mnist.ipynb \
  --ExecutePreprocessor.kernel_name=embeddings \
  --ExecutePreprocessor.timeout=1800 \
  --output-dir=notebooks_executed
```

Los notebooks ejecutados se guardan en una carpeta independiente para conservar los archivos originales.

---

## 6. Baseline y entrenamiento

### 6.1. Baseline de píxeles

Como punto de referencia, se utiliza un método de recuperación basado directamente en los píxeles de las imágenes, sin entrenar una red neuronal.

El baseline utiliza las mismas particiones y el mismo protocolo de evaluación que los modelos de embeddings.

Synthetic Glyphs:

```bash
python scripts/baseline_pixels.py \
  --config configs/synthetic.yaml
```

Fashion-MNIST:

```bash
python scripts/baseline_pixels.py \
  --config configs/fashion_mnist.yaml
```

### 6.2. Arquitectura del modelo

La arquitectura principal utiliza una red convolucional `small_cnn`, seguida de un head MLP que proyecta las características extraídas a un espacio de embeddings de 64 dimensiones.

```mermaid
flowchart LR
    A[Imagen] --> B[Small CNN]
    B --> C[Características]
    C --> D[MLP Head]
    D --> E[Embedding]
    E --> F[Normalización L2]
    F --> G[ArcFace o CosFace]
    G --> H[Cross Entropy]
```

Durante el entrenamiento, ArcFace o CosFace introducen un margen en los logits de clasificación para favorecer representaciones discriminativas.

Durante la evaluación, se utilizan los embeddings normalizados y la similitud coseno para recuperar imágenes relevantes de la galería.

### 6.3. Funciones de pérdida

#### ArcFace

ArcFace introduce un margen angular aditivo en el logit correspondiente a la clase verdadera.

$$
s\cos(\theta_y+m)
$$

Donde:

- $\theta_y$ es el ángulo entre el embedding y el centro de su clase.
- $m$ es el margen angular.
- $s$ es el factor de escala.

El objetivo es favorecer la separación angular entre las representaciones de diferentes identidades.

#### CosFace

CosFace introduce un margen aditivo directamente sobre la similitud coseno.

$$
s(\cos(\theta_y)-m)
$$

Aunque ambas funciones buscan mejorar la capacidad discriminativa de los embeddings, el margen se incorpora de manera diferente.

### 6.4. Configuración de entrenamiento

| Hiperparámetro | Synthetic | Fashion-MNIST |
|---|---:|---:|
| Backbone | small_cnn | small_cnn |
| Head | MLP | MLP |
| Dimensión del embedding | 64 | 64 |
| Función de pérdida | ArcFace | ArcFace |
| Épocas | 15 | 8 |
| Batch size | 64 | 128 |
| Learning rate | 0.001 | 0.001 |
| Weight decay | 0.0005 | 0.0005 |
| Optimizador | AdamW | AdamW |
| Escala ArcFace | 30 | 30 |
| Margen ArcFace | 0.4 | 0.4 |
| Semilla | 0 | 0 |

### 6.5. Entrenar los modelos

Synthetic Glyphs:

```bash
python scripts/run_train.py \
  --config configs/synthetic.yaml
```

Fashion-MNIST:

```bash
python scripts/run_train.py \
  --config configs/fashion_mnist.yaml
```

El dispositivo de entrenamiento se detecta automáticamente.

También puede especificarse manualmente:

| Dispositivo | Descripción |
|---|---|
| `cpu` | Procesador convencional |
| `mps` | Aceleración gráfica en equipos Apple Silicon |
| `cuda` | GPU NVIDIA compatible con CUDA |

Por ejemplo, para ejecutar los modelos utilizando MPS:

```bash
python scripts/run_train.py \
  --config configs/synthetic.yaml \
  --device mps
```

```bash
python scripts/run_train.py \
  --config configs/fashion_mnist.yaml \
  --device mps
```

La opción `--set CLAVE=VALOR` permite modificar parámetros de configuración sin editar los archivos YAML.

Por ejemplo:

```bash
python scripts/run_train.py \
  --config configs/synthetic.yaml \
  --set embedding_dim=128
```

También es posible modificar la carpeta de salida:

```bash
python scripts/run_train.py \
  --config configs/synthetic.yaml \
  --set out_dir=runs_verification/synthetic
```

### 6.6. Archivos generados

Cada entrenamiento genera una carpeta dentro de `runs/`, salvo que se especifique otro directorio:

```text
runs/
└── <nombre_del_experimento>/
    ├── config.yaml
    ├── metrics.csv
    ├── best.pt
    └── test.json
```

| Archivo | Descripción |
|---|---|
| `config.yaml` | Configuración utilizada en el entrenamiento |
| `metrics.csv` | Pérdida y métricas de validación por época |
| `best.pt` | Checkpoint seleccionado mediante validación |
| `test.json` | Resultados finales de evaluación open-set |

El checkpoint se selecciona utilizando exclusivamente el conjunto de validación.

El conjunto de prueba se evalúa una sola vez al finalizar cada entrenamiento. Los resultados de prueba se utilizan para el análisis experimental y no para seleccionar la mejor época.

---

## 7. Resultados principales

### 7.1. Métricas de evaluación

Se utilizaron cuatro métricas para evaluar diferentes propiedades del espacio de embeddings.

| Métrica | Interpretación |
|---|---|
| Recall@1 | Proporción de queries cuyo primer resultado pertenece a la identidad correcta |
| Recall@5 | Proporción de queries con al menos una coincidencia relevante entre los primeros cinco resultados |
| mAP | Mean Average Precision; evalúa la calidad del ordenamiento global de imágenes relevantes |
| TAR@FAR=1% | Tasa de aceptación verdadera cuando la tasa de aceptación falsa se fija en 1% |

Recall@1, Recall@5 y mAP evalúan la recuperación de imágenes, mientras que TAR permite estudiar la capacidad de verificación de identidades.

### 7.2. Comparación contra el baseline

Los siguientes resultados corresponden a los experimentos originales publicados en el repositorio.

| Dataset | Modelo | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---|---:|---:|---:|---:|
| Synthetic | Píxeles | 0.798 | 0.915 | 0.361 | 0.242 |
| Synthetic | ArcFace | **0.978** | **0.998** | **0.809** | **0.736** |
| Fashion-MNIST | Píxeles | **0.999** | **1.000** | 0.843 | 0.344 |
| Fashion-MNIST | ArcFace | 0.992 | 0.998 | **0.973** | **0.737** |

### 7.3. Synthetic Glyphs

El modelo basado en ArcFace supera al baseline de píxeles en las cuatro métricas evaluadas.

| Métrica | Mejora |
|---|---:|
| Recall@1 | +18.0 pp |
| Recall@5 | +8.3 pp |
| mAP | +44.8 pp |
| TAR@FAR=1% | +49.4 pp |

Los resultados muestran que los embeddings aprendidos permiten recuperar y verificar identidades desconocidas con mayor precisión que la comparación directa de píxeles.

![Curvas de entrenamiento Synthetic Glyphs](results/curves_synthetic.png)

### 7.4. Fashion-MNIST

El baseline de píxeles presenta un Recall@1 cercano al 100%, lo que limita el margen de mejora en esta métrica.

Sin embargo, ArcFace mejora considerablemente las métricas de recuperación global y verificación.

| Métrica | Diferencia |
|---|---:|
| Recall@1 | -0.7 pp |
| Recall@5 | -0.2 pp |
| mAP | +13.0 pp |
| TAR@FAR=1% | +39.3 pp |

Estos resultados muestran que un Recall@1 elevado no necesariamente implica que el espacio de representación sea adecuado para todas las tareas.

![Curvas de entrenamiento Fashion-MNIST](results/curves_fashion_mnist.png)

Los resultados completos se encuentran en:

- [Comparación de resultados](results/comparison.md)
- [Resultados en CSV](results/comparison.csv)
- [Baseline Synthetic](results/baseline_synthetic.txt)
- [Baseline Fashion-MNIST](results/baseline_fashion_mnist.txt)

---

## 8. Experimentos adicionales

Se realizaron experimentos adicionales para evaluar el efecto de:

1. La función de pérdida: ArcFace frente a CosFace.
2. La dimensionalidad del embedding.
3. La arquitectura del head: MLP frente a una capa lineal.

### 8.1. Diseño experimental

| Experimento | Función de pérdida | Dimensión | Head | Semillas |
|---|---|---:|---|---|
| arcface64 | ArcFace | 64 | MLP | 0, 1, 2 |
| cosface64 | CosFace | 64 | MLP | 0, 1, 2 |
| arcface32 | ArcFace | 32 | MLP | 0 |
| arcface128 | ArcFace | 128 | MLP | 0 |
| arcface256 | ArcFace | 256 | MLP | 0 |
| linear64 | ArcFace | 64 | Linear | 0 |

En total, se realizaron 10 entrenamientos adicionales por dataset, para un total de 20 experimentos.

La semilla de partición se mantiene fija mediante `split_seed=0`, permitiendo comparar las configuraciones sobre las mismas imágenes e identidades.

### 8.2. Reproducir los experimentos

#### Synthetic Glyphs

Comparación de ArcFace y CosFace:

```bash
python scripts/run_extras.py \
  --dataset synthetic \
  --experiments arcface64 cosface64 \
  --seeds 0 1 2
```

Ablación de dimensionalidad y arquitectura:

```bash
python scripts/run_extras.py \
  --dataset synthetic \
  --experiments arcface32 arcface128 arcface256 linear64 \
  --seeds 0
```

#### Fashion-MNIST

Comparación de ArcFace y CosFace:

```bash
python scripts/run_extras.py \
  --dataset fashion_mnist \
  --experiments arcface64 cosface64 \
  --seeds 0 1 2
```

Ablación de dimensionalidad y arquitectura:

```bash
python scripts/run_extras.py \
  --dataset fashion_mnist \
  --experiments arcface32 arcface128 arcface256 linear64 \
  --seeds 0
```

Para utilizar aceleración MPS y dos workers, se pueden agregar los siguientes argumentos a cada comando:

```bash
--device mps --workers 2
```

Los experimentos se guardan en `runs_extras/`.

El script omite automáticamente las corridas que ya cuentan con un archivo `test.json`, lo que permite continuar experimentos interrumpidos sin repetir los entrenamientos completados.

### 8.3. Generar reportes

Una vez completados los experimentos:

```bash
python scripts/report_extras.py
```

El script genera los siguientes archivos:

```text
results_extras/
├── metrics_by_seed.csv
├── summary.csv
├── paired_deltas.csv
├── synthetic_loss.png
├── synthetic_val_loss.png
├── synthetic_val_acc.png
├── fashion_mnist_loss.png
├── fashion_mnist_val_loss.png
└── fashion_mnist_val_acc.png
```

Estos archivos contienen:

- Resultados individuales por semilla.
- Medias y desviaciones estándar muestrales.
- Diferencias pareadas respecto a ArcFace64.
- Curvas de entrenamiento y validación.

Los resultados originales del equipo se conservan en `results/extras/`.

### 8.4. ArcFace vs. CosFace

Resultados originales promedio de tres semillas:

| Dataset | Loss | Recall@1 | mAP | TAR@FAR=1% |
|---|---|---:|---:|---:|
| Synthetic | ArcFace | **0.9667** | **0.7990** | **0.7230** |
| Synthetic | CosFace | 0.9617 | 0.7833 | 0.7072 |
| Fashion-MNIST | ArcFace | 0.9933 | **0.9635** | **0.6628** |
| Fashion-MNIST | CosFace | **0.9947** | 0.8993 | 0.4233 |

![Comparación de mAP](results/extras/comparacion_mAP.png)

![Comparación de TAR](results/extras/comparacion_tar.png)

En Synthetic Glyphs, ambas funciones de pérdida presentan resultados similares.

En Fashion-MNIST, ArcFace obtiene mejores resultados en mAP y TAR, mientras que CosFace presenta un Recall@1 ligeramente superior.

### 8.5. Ablación de dimensionalidad

Se evaluaron embeddings de 32, 64, 128 y 256 dimensiones para estudiar el compromiso entre el tamaño de la representación y el desempeño.

![Ablación de dimensionalidad](results/extras/ablacion_dimensiones.png)

Una mayor dimensionalidad puede proporcionar más capacidad de representación, pero no garantiza mejores resultados en todas las métricas.

La configuración de 64 dimensiones constituye una alternativa razonable entre tamaño y desempeño.

### 8.6. Ablación de arquitectura

Se comparó el head MLP con una proyección lineal, manteniendo fija la dimensión del embedding en 64.

| Arquitectura | Parámetros del head |
|---|---:|
| MLP | 99,904 |
| Linear | 8,256 |

El head lineal reduce aproximadamente un 91.7% de los parámetros de esta parte de la arquitectura.

![Ablación del head](results/extras/ablacion_head.png)

La reducción de parámetros representa una alternativa de menor complejidad, aunque su impacto sobre las métricas depende del dataset y de la ejecución.

El análisis detallado se encuentra en el [reporte completo de experimentos adicionales](results/extras/REPORTE_FINAL.md).

---

## 9. Resultados no esperados y dificultades

Durante el desarrollo y la reproducción de los experimentos se identificaron resultados que no necesariamente coincidieron con las expectativas iniciales.

### 9.1. El modelo no supera al baseline en todas las métricas

En Fashion-MNIST, el baseline de píxeles obtuvo un Recall@1 de 0.999, superior al 0.992 del modelo basado en ArcFace.

Este resultado muestra que aprender una representación mediante una red neuronal no garantiza una mejora en todas las métricas.

Una posible explicación es que las dos categorías desconocidas, Bag y Ankle boot, presentan diferencias visuales suficientemente marcadas para que la comparación directa de píxeles encuentre fácilmente un primer vecino relevante.

Sin embargo, ArcFace obtuvo mejoras importantes en mAP y TAR, lo que evidencia su utilidad para el ordenamiento global y la verificación de identidades.

### 9.2. Una mayor dimensionalidad no garantiza mejores resultados

Inicialmente, podría esperarse que incrementar la dimensión del embedding permitiera construir representaciones más informativas.

Sin embargo, los experimentos de Fashion-MNIST mostraron que aumentar la dimensionalidad no necesariamente mejora el desempeño.

En la reproducción local se obtuvieron los siguientes resultados:

| Dimensión | mAP | TAR |
|---:|---:|---:|
| 32 | 0.9708 | 0.7611 |
| 64 | 0.9732 | 0.7065 |
| 128 | 0.9673 | 0.7658 |
| 256 | 0.9658 | 0.6375 |

El embedding de 32 dimensiones obtuvo un TAR superior al de 256 dimensiones, utilizando únicamente una octava parte de los componentes.

Esto muestra que una mayor capacidad de representación no implica necesariamente una mejor generalización a identidades desconocidas.

### 9.3. CosFace no mejora consistentemente a ArcFace

Aunque CosFace obtuvo resultados competitivos en Recall@1, presentó un desempeño considerablemente inferior en mAP y TAR para Fashion-MNIST.

En Synthetic Glyphs, las diferencias entre ambas funciones de pérdida fueron pequeñas e incluso cambiaron entre la ejecución original y la reproducción local.

En particular, CosFace obtuvo un mAP ligeramente superior a ArcFace en la reproducción local de Synthetic Glyphs.

Por lo tanto, no se puede establecer que una función de pérdida sea universalmente superior a la otra.

### 9.4. Compromiso entre complejidad y desempeño

La sustitución del head MLP por una proyección lineal permitió reducir aproximadamente el 91.7% de los parámetros del head.

Sin embargo, durante la reproducción local se observó una disminución en mAP y TAR para ambos datasets.

| Dataset | Head | mAP | TAR |
|---|---|---:|---:|
| Synthetic | MLP | 0.8100 | 0.7367 |
| Synthetic | Linear | 0.7746 | 0.6694 |
| Fashion-MNIST | MLP | 0.9732 | 0.7065 |
| Fashion-MNIST | Linear | 0.9628 | 0.6117 |

En Fashion-MNIST, el TAR disminuyó aproximadamente 9.5 puntos porcentuales, mientras que en Synthetic Glyphs disminuyó 6.7 puntos porcentuales.

Esto evidencia un compromiso entre la complejidad de la arquitectura y la calidad de las representaciones aprendidas en estas ejecuciones.

### 9.5. Variabilidad entre ejecuciones

A pesar de mantener las semillas y las configuraciones experimentales, algunos resultados de la reproducción local difirieron de los resultados originales.

Las diferencias pueden estar relacionadas con el dispositivo de cómputo, las operaciones no deterministas y las condiciones del entorno de ejecución, aunque no se aisló experimentalmente su origen.

Por ello, distinguimos entre:

- **Reproducibilidad funcional:** capacidad de ejecutar correctamente el pipeline completo.
- **Reproducibilidad numérica:** capacidad de obtener resultados numéricos idénticos bajo las mismas configuraciones.

En nuestro caso, se comprobó la reproducibilidad funcional y se obtuvieron resultados numéricamente consistentes en términos generales, aunque no idénticos.

### 9.6. Dificultades técnicas

Durante la verificación, la primera ejecución automatizada del notebook de Fashion-MNIST fue interrumpida manualmente antes de finalizar.

Posteriormente, se ejecutó nuevamente con un tiempo de espera mayor y terminó correctamente, sin necesidad de modificar el código.

También se presentó una advertencia de Jupyter relacionada con la comunicación mediante TCP sin cifrado. Esta advertencia no impidió la ejecución de los notebooks ni representó un error en el pipeline de datos.

Al finalizar la revisión:

- Ambos notebooks se ejecutaron correctamente.
- Las 37 pruebas unitarias fueron aprobadas.
- Los dos baselines fueron reproducidos.
- Los 22 entrenamientos se completaron exitosamente.

---

## 10. Reproducibilidad y validación

El 7 de diciembre de 2026 se realizó una nueva ejecución local de los experimentos para verificar el funcionamiento integral del repositorio.

### 10.1. Ambiente de ejecución

| Componente | Configuración |
|---|---|
| Sistema operativo | macOS |
| Python | 3.11.3 |
| PyTorch | 2.2.2 |
| Dispositivo | MPS |
| Ambiente virtual | venv |

### 10.2. Comprobaciones realizadas

| Comprobación | Resultado |
|---|---|
| Smoke test | Exitoso |
| Pruebas unitarias | 37/37 aprobadas |
| Notebooks EDA | 2/2 ejecutados |
| Validación de particiones open-set | Exitosa |
| Ausencia de fuga de identidades entre entrenamiento y prueba | Comprobada |
| Baselines | 2/2 reproducidos |
| Entrenamientos principales | 2/2 completados |
| Experimentos adicionales | 20/20 completados |
| Generación de reportes | Exitosa |

La última ejecución de las pruebas unitarias obtuvo:

```text
37 passed in 3.35s
```

### 10.3. Resultados principales reproducidos

| Dataset | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---:|---:|---:|---:|
| Synthetic | 0.975 | 0.998 | 0.810 | 0.737 |
| Fashion-MNIST | 0.994 | 0.998 | 0.973 | 0.707 |

Los resultados reproducidos son consistentes con los originales, aunque no necesariamente idénticos.

### 10.4. Comparación reproducida de funciones de pérdida

Media y desviación estándar muestral de tres semillas:

| Dataset | Modelo | Recall@1 | mAP | TAR@FAR=1% |
|---|---|---:|---:|---:|
| Synthetic | ArcFace | 0.9650 | 0.7952 ± 0.0136 | 0.7289 ± 0.0243 |
| Synthetic | CosFace | 0.9617 | 0.7978 ± 0.0160 | 0.7239 ± 0.0215 |
| Fashion-MNIST | ArcFace | 0.9926 | 0.9670 ± 0.0058 | 0.6756 ± 0.0273 |
| Fashion-MNIST | CosFace | 0.9955 | 0.8949 ± 0.0143 | 0.4000 ± 0.0330 |

En la nueva ejecución se mantiene la ventaja de ArcFace en mAP y TAR para Fashion-MNIST.

En Synthetic Glyphs, ambas funciones de pérdida presentan un desempeño similar, con una ligera ventaja de CosFace en mAP.

### 10.5. Ablación reproducida de dimensionalidad

Resultados correspondientes a la semilla 0.

#### Synthetic Glyphs

| Dimensión | Recall@1 | Recall@5 | mAP | TAR |
|---:|---:|---:|---:|---:|
| 32 | 0.9400 | 0.9850 | 0.7415 | 0.6567 |
| 64 | 0.9750 | 0.9975 | 0.8100 | 0.7367 |
| 128 | **0.9800** | **1.0000** | 0.8165 | 0.7456 |
| 256 | 0.9700 | 0.9975 | **0.8339** | **0.7806** |

#### Fashion-MNIST

| Dimensión | Recall@1 | Recall@5 | mAP | TAR |
|---:|---:|---:|---:|---:|
| 32 | 0.9934 | 0.9977 | 0.9708 | 0.7611 |
| 64 | **0.9936** | **0.9981** | **0.9732** | 0.7065 |
| 128 | 0.9894 | 0.9937 | 0.9673 | **0.7658** |
| 256 | 0.9929 | 0.9973 | 0.9658 | 0.6375 |

En Synthetic Glyphs, aumentar la dimensionalidad mejoró progresivamente mAP y TAR en la ejecución local.

En Fashion-MNIST, no se observó una relación monotónica entre dimensionalidad y desempeño.

### 10.6. Verificar el número de experimentos

Para comprobar que se completaron los 20 experimentos adicionales:

```bash
find runs_extras -name test.json | wc -l
```

Resultado esperado para el diseño experimental descrito:

```text
20
```

Para consultar los resultados generados:

```bash
cat results_extras/summary.csv
```

```bash
cat results_extras/metrics_by_seed.csv
```

```bash
cat results_extras/paired_deltas.csv
```

La reproducción de los experimentos permitió verificar el funcionamiento del pipeline de datos, el entrenamiento, la evaluación y la generación de reportes sin necesidad de modificar el código fuente.

---

## 11. Conclusiones

Los experimentos realizados permiten establecer las siguientes conclusiones:

- Los embeddings aprendidos mejoran la recuperación global y la verificación respecto al baseline de píxeles en ambos datasets.

- El protocolo open-set permite evaluar la capacidad del modelo para generalizar a identidades no observadas durante el entrenamiento.

- La correcta construcción de las particiones es fundamental para evitar la fuga de identidades y obtener métricas representativas del desempeño.

- Un Recall@1 elevado no garantiza un buen desempeño en métricas como mAP o TAR.

- ArcFace presenta mejores resultados en recuperación global y verificación para Fashion-MNIST, mientras que en Synthetic Glyphs ambas funciones de pérdida presentan resultados similares.

- Aumentar la dimensionalidad del embedding no garantiza una mejora en todas las métricas.

- El head lineal representa una alternativa de menor complejidad, aunque puede presentar una reducción en la capacidad de verificación.

- ArcFace con embeddings de 64 dimensiones y head MLP constituye una configuración de referencia razonable por su equilibrio entre dimensionalidad y desempeño.

- La ejecución completa del repositorio confirma la reproducibilidad funcional del proyecto y la consistencia general de sus resultados.

En conjunto, los resultados muestran que la calidad de un espacio de embeddings no debe evaluarse mediante una única métrica, sino considerando diferentes tareas, características de los datos y compromisos computacionales.

---

## 12. Limitaciones y trabajo futuro

Los resultados deben interpretarse considerando las siguientes limitaciones:

- Se utiliza una única partición fija por dataset.
- La comparación de funciones de pérdida considera únicamente tres semillas.
- Las ablaciones de dimensionalidad y arquitectura utilizan una sola semilla.
- Fashion-MNIST considera solamente dos categorías desconocidas durante la evaluación.
- En Fashion-MNIST, las identidades representan categorías de prendas y no objetos individuales.
- Los márgenes utilizados en ArcFace y CosFace no son directamente equivalentes.
- No se realizaron mediciones específicas de latencia de inferencia.
- El umbral de verificación no se calibró utilizando un conjunto independiente.
- No se aisló experimentalmente el origen de las diferencias numéricas entre ejecuciones.
- Los resultados obtenidos sobre las identidades de prueba no constituyen evidencia de superioridad universal de una arquitectura o función de pérdida.

Como trabajo futuro, se propone:

1. Evaluar múltiples particiones open-set.
2. Incrementar el número de semillas.
3. Incorporar otros backbones, como ResNet18 y MobileNet.
4. Evaluar datasets con un mayor número de identidades desconocidas.
5. Analizar el compromiso entre dimensionalidad, almacenamiento, latencia y desempeño.
6. Calibrar los umbrales de verificación utilizando un conjunto independiente.
7. Explorar estrategias adicionales de aprendizaje métrico, como Triplet Loss.

---

## 13. Referencias

- Gerard, F. (2026). *Intro to embeddings* [Repositorio de código y material didáctico]. GitHub.  
  https://github.com/felipegerard/intro-to-embeddings

- Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.  
  https://arxiv.org/abs/1801.07698

- Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). CosFace: Large margin cosine loss for deep face recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.  
  https://arxiv.org/abs/1801.09414

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms. *arXiv preprint arXiv:1708.07747*.  
  https://arxiv.org/abs/1708.07747

### Documentación técnica

- PyTorch: https://pytorch.org/docs/stable/index.html
- Torchvision: https://docs.pytorch.org/vision/stable/index.html
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist

---

## Presentación final

La presentación del proyecto contiene la descripción del problema, el diseño experimental, el pipeline de datos, los resultados principales, los experimentos adicionales y las conclusiones del equipo.

**[Consultar presentación final en Google Slides](https://docs.google.com/presentation/d/1Cnn_0b3c-HPaMt_09tQ5PY0LWtvFnzCo4LPm3-MZIuk/edit?usp=sharing)**

---


## Licencia

Código bajo MIT ([LICENSE](LICENSE)).

Material didáctico bajo CC BY-NC-ND 4.0 ([LICENSE-MATERIAL.md](LICENSE-MATERIAL.md)).

Se conservan los créditos y las licencias del repositorio original.