"""Exporta Fashion-MNIST a una carpeta por clase.

Junta los splits de entrenamiento y prueba de torchvision (70 000 imágenes,
7 000 por clase) y las guarda en `data/fashion_mnist/<clase>/NNNNN.png`. Las
clases son 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal,
6 Shirt, 7 Sneaker, 8 Bag y 9 Ankle boot. Se entrena con las clases 0–7 y se
evalúa con 8 y 9.

    python scripts/export_fashion_mnist.py
"""

import argparse
from collections import defaultdict
from pathlib import Path

from torchvision.datasets import FashionMNIST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/fashion_mnist"))
    parser.add_argument("--per-class", type=int, default=None, help="imágenes por clase; por defecto, todas")
    parser.add_argument("--download-dir", type=Path, default=Path("data/_downloads"))
    args = parser.parse_args()

    def completo() -> bool:
        return args.per_class is not None and len(counts) == 10 and min(counts.values()) >= args.per_class

    counts = defaultdict(int)
    for train in (True, False):
        dataset = FashionMNIST(args.download_dir, train=train, download=True)
        for image, label in dataset:
            if args.per_class is not None and counts[label] >= args.per_class:
                continue
            folder = args.out / str(label)
            folder.mkdir(parents=True, exist_ok=True)
            image.save(folder / f"{counts[label]:05d}.png")
            counts[label] += 1
            if completo():
                break
        if completo():
            break

    print(f"{sum(counts.values())} imágenes en {args.out} ({len(counts)} clases)")
    for label, count in sorted(counts.items()):
        print(f"  clase {label}: {count} imágenes")


if __name__ == "__main__":
    main()
