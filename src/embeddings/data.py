"""Pipeline de datos para el entrenamiento de embeddings.

Implementación para los datasets Synthetic Glyphs y Fashion-MNIST.

Componentes:
1. make_open_set_split: partición reproducible por identidad.
2. IdentityImageDataset: carga de imágenes y asignación de etiquetas.
3. build_transforms: transformaciones de entrenamiento y evaluación.

Formato esperado:
    data/<dataset>/<identidad>/<imagen>.png
"""

import random

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# (ruta de la imagen, nombre de su identidad)
Item = tuple[Path, str]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class Split:
    train: list[Item]
    val: list[Item]
    gallery: list[Item]
    query: list[Item]


def make_open_set_split(
    root: Path,
    test_frac: float = 0.2,
    test_ids: list[str] | None = None,
    gallery_frac: float = 0.5,
    val_frac: float = 0.1,
    min_images: int = 2,
    seed: int = 0,
) -> Split:
    """Construye una partición open-set reproducible por identidad.

    Las identidades de entrenamiento y prueba son disjuntas.
    Las imágenes de prueba se distribuyen entre galería y consultas.
    La validación contiene imágenes de identidades de entrenamiento.
    """

    rng = random.Random(seed)

    # 1. Identificar carpetas e imágenes válidas
    identities = {}

    for folder in sorted(root.iterdir()):

        if not folder.is_dir():
            continue

        images = [
            path
            for path in sorted(folder.iterdir())
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        # Conservar identidades con suficientes imágenes
        if len(images) >= max(2, min_images):
            identities[folder.name] = images

    all_ids = sorted(identities)

    # 2. Seleccionar identidades de prueba
    if test_ids is not None:

        test_ids = {str(identity) for identity in test_ids}

        unknown_ids = test_ids - set(all_ids)

        if unknown_ids:
            raise ValueError(
                f"Identidades de prueba inválidas: {unknown_ids}"
            )

    else:

        n_test = round(len(all_ids) * test_frac)

        test_ids = set(rng.sample(all_ids, n_test))

    # Identidades disponibles para entrenamiento
    train_ids = [
        identity
        for identity in all_ids
        if identity not in test_ids
    ]

    train = []
    val = []
    gallery = []
    query = []

    # 3. Construir galería y consultas
    for identity in sorted(test_ids):

        images = identities[identity].copy()

        rng.shuffle(images)

        n_gallery = round(len(images) * gallery_frac)

        # Garantizar al menos una imagen en cada conjunto
        n_gallery = max(
            1, min(n_gallery, len(images) - 1)
        )

        gallery.extend(
            (path, identity)
            for path in images[:n_gallery]
        )

        query.extend(
            (path, identity)
            for path in images[n_gallery:]
        )

    # 4. Construir entrenamiento y validación
    for identity in train_ids:

        images = identities[identity].copy()

        rng.shuffle(images)

        n_val = 0

        if val_frac > 0 and len(images) >= 3:

            n_val = round(len(images) * val_frac)

            # Conservar al menos dos imágenes en entrenamiento
            n_val = max(
                1, min(n_val, len(images) - 2)
            )

        val.extend(
            (path, identity)
            for path in images[:n_val]
        )

        train.extend(
            (path, identity)
            for path in images[n_val:]
        )

    return Split(
        train=train,
        val=val,
        gallery=gallery,
        query=query
    )


class IdentityImageDataset(Dataset):
    """Dataset de PyTorch para imágenes etiquetadas por identidad."""

    def __init__(
        self,
        items: list[Item],
        transform: Callable,
        grayscale: bool = True,
    ):

        self.items = items
        self.transform = transform
        self.grayscale = grayscale

        # Metadatos utilizados durante la evaluación
        self.paths = [
            str(path)
            for path, _ in items
        ]

        self.identities = [
            identity
            for _, identity in items
        ]

        # Asignación determinista de etiquetas numéricas
        unique_ids = sorted(set(self.identities))

        self.class_to_idx = {
            identity: idx
            for idx, identity in enumerate(unique_ids)
        }

        self.num_classes = len(unique_ids)

    def __len__(self) -> int:

        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:

        path, identity = self.items[i]

        # Carga de la imagen
        with Image.open(path) as img:

            mode = "L" if self.grayscale else "RGB"

            image = img.convert(mode)

            tensor = self.transform(image)

        # Etiqueta numérica de la identidad
        label = self.class_to_idx[identity]

        return tensor, label


def build_transforms(
    image_size: int,
    grayscale: bool = True,
) -> tuple[Callable, Callable]:
    """Define transformaciones de entrenamiento y evaluación.

    Se utilizan transformaciones geométricas conservadoras para
    preservar las características de cada identidad.
    """

    # Transformaciones de entrenamiento
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),

        transforms.RandomAffine(
            degrees=8,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0
        ),

        transforms.ToTensor()
    ])

    # Preprocesamiento determinista de evaluación
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),

        transforms.ToTensor()
    ])

    return train_tf, eval_tf