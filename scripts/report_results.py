"""Arma el reporte de resultados: curvas de entrenamiento y tabla modelo vs píxeles.

Toma la última ejecución de cada dataset en `runs/` y la línea base de píxeles
guardada en `results/baseline_<dataset>.txt`, para escribir en `results/`. Tiene la siguiente
estructura:

    results/<dataset>/            copia de metrics.csv, test.json y config.yaml
    results/curves_<dataset>.png  pérdida (entrenamiento y validación) y exactitud
    results/comparison.csv        modelo vs píxeles, una fila por método y dataset
    results/comparison.md         la misma tabla, lista para pegar en la presentación

    mkdir -p results
    python scripts/baseline_pixels.py --config configs/synthetic.yaml | tee results/baseline_synthetic.txt
    python scripts/baseline_pixels.py --config configs/fashion_mnist.yaml | tee results/baseline_fashion_mnist.txt
    python scripts/report_results.py

"""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (clave en test.json, nombre en la tabla)
METRICS = [
    ("recall@1", "R@1"),
    ("recall@5", "R@5"),
    ("mAP", "mAP"),
    ("tar@far=1e-2", "TAR@FAR=1e-2"),
]

# la línea que imprime baseline_pixels.py
BASELINE_RE = re.compile(r"R@1\s+([\d.]+)\s+R@5\s+([\d.]+)\s+mAP\s+([\d.]+)\s+TAR@FAR=1e-2\s+([\d.]+)")

INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def find_run(runs_dir: Path, dataset: str, backbone: str) -> Path | None:
    """La corrida más reciente del dataset (el nombre termina en AAAAMMDD-HHMMSS)."""
    done = [p for p in runs_dir.glob(f"{dataset}_{backbone}_*") if (p / "test.json").exists()]
    return sorted(done)[-1] if done else None


def read_metrics(path: Path) -> list[dict[str, float]]:
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_baseline(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    matches = BASELINE_RE.findall(path.read_text(encoding="utf-8"))
    if not matches:
        return None
    return {key: float(value) for (key, _), value in zip(METRICS, matches[-1])}


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK_SOFT)
    ax.yaxis.label.set_color(INK_SOFT)


def plot_curves(dataset: str, rows: list[dict[str, float]], best_epoch: int, out: Path) -> None:
    epochs = [int(r["epoch"]) for r in rows]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="white")

    ax_loss.plot(epochs, [r["loss"] for r in rows], color=BLUE, linewidth=2, label="entrenamiento")
    ax_loss.plot(epochs, [r["val_loss"] for r in rows], color=ORANGE, linewidth=2, label="validación")
    ax_loss.set_title("Pérdida ArcFace por época", loc="left", color=INK, fontsize=11)
    ax_loss.set_ylabel("pérdida")
    ax_loss.legend(frameon=False, labelcolor=INK, fontsize=9)

    ax_acc.plot(epochs, [r["val_acc"] for r in rows], color=BLUE, linewidth=2)
    ax_acc.set_title("Exactitud en validación por época", loc="left", color=INK, fontsize=11)
    ax_acc.set_ylabel("exactitud")

    for ax in (ax_loss, ax_acc):
        style_axes(ax)
        ax.set_xlabel("época")
        ax.set_xticks(epochs if len(epochs) <= 15 else range(0, epochs[-1] + 1, 5))
        ax.axvline(best_epoch, color=INK_SOFT, linestyle="--", linewidth=1)
    ax_acc.text(
        best_epoch, ax_acc.get_ylim()[0], f" mejor época ({best_epoch})",
        color=INK_SOFT, fontsize=8, ha="right", va="bottom", rotation=90,
    )

    fig.suptitle(dataset, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", default=["synthetic", "fashion_mnist"])
    parser.add_argument("--backbone", default="small_cnn")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="DATASET=RUTA",
        help="usa esta corrida en vez de la más reciente; se puede repetir",
    )
    args = parser.parse_args()

    chosen = dict(pair.split("=", 1) for pair in args.run)
    args.out.mkdir(parents=True, exist_ok=True)

    table = []
    for dataset in args.datasets:
        run = Path(chosen[dataset]) if dataset in chosen else find_run(args.runs_dir, dataset, args.backbone)
        if run is None or not (run / "test.json").exists():
            print(f"⚠  sin corrida terminada para {dataset} en {args.runs_dir}; se omite")
            continue

        test = json.loads((run / "test.json").read_text())
        rows = read_metrics(run / "metrics.csv")
        print(f"{dataset}: {run}")

        dest = args.out / dataset
        dest.mkdir(exist_ok=True)
        for name in ("metrics.csv", "test.json", "config.yaml"):
            shutil.copy2(run / name, dest / name)

        plot_curves(dataset, rows, int(test["epoch"]), args.out / f"curves_{dataset}.png")

        baseline = read_baseline(args.out / f"baseline_{dataset}.txt")
        if baseline is None:
            print(f"⚠  falta {args.out / f'baseline_{dataset}.txt'}: la tabla queda sin línea base de {dataset}")

        model = {key: test[key] for key, _ in METRICS}
        table.append({"dataset": dataset, "method": "Píxeles crudos", **(baseline or {key: None for key, _ in METRICS})})
        table.append({"dataset": dataset, "method": f"ArcFace · {args.backbone} (época {int(test['epoch'])})", **model})
        if baseline:
            table.append({
                "dataset": dataset,
                "method": "Diferencia (modelo − píxeles)",
                **{key: model[key] - baseline[key] for key, _ in METRICS},
            })

    if not table:
        raise SystemExit("No hay elementos a reportar")

    with open(args.out / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "method"] + [key for key, _ in METRICS])
        writer.writeheader()
        writer.writerows(table)

    header = "| Dataset | Método | " + " | ".join(name for _, name in METRICS) + " |"
    lines = [header, "|" + "---|" * (2 + len(METRICS))]
    for row in table:
        values = " | ".join(fmt(row[key]) for key, _ in METRICS)
        lines.append(f"| {row['dataset']} | {row['method']} | {values} |")
    markdown = "\n".join(lines) + "\n"
    (args.out / "comparison.md").write_text(markdown, encoding="utf-8")

    print(f"\n{markdown}\nArchivos en {args.out}/")


if __name__ == "__main__":
    main()
