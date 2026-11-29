from pathlib import Path
from collections import Counter

from torchvision.datasets import FashionMNIST


def main():
    output_dir = Path("data/fashion_mnist")
    counts = Counter()

    for train in (True, False):

        dataset = FashionMNIST(
            root="data/raw",
            train=train,
            download=True
        )

        for image, label in dataset:

            folder = output_dir / str(label)
            folder.mkdir(parents=True, exist_ok=True)

            filename = f"{counts[label]:05d}.png"

            image.save(folder / filename)

            counts[label] += 1

    print(f"Identidades: {len(counts)}")
    print(f"Total de imágenes: {sum(counts.values())}")

    for label, count in sorted(counts.items()):
        print(f"Identidad {label}: {count} imágenes")


if __name__ == "__main__":
    main()