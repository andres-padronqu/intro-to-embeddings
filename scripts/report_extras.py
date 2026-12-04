"""Resume corridas terminadas sin modificar los resultados originales."""
import csv
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = ['recall@1', 'recall@5', 'mAP', 'tar@far=1e-2']


def save_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    out = Path('results_extras')
    out.mkdir(exist_ok=True)
    rows, curves = [], {}
    for folder in sorted(Path('runs_extras').glob('*/*/seed_*')):
        done = sorted(folder.glob('*/test.json'))
        if not done:
            continue
        run = done[-1].parent
        dataset, experiment, seed = folder.parts[-3:]
        rows.append(dict(dataset=dataset, experiment=experiment, seed=int(seed[5:]),
                         **json.loads((run / 'test.json').read_text())))
        with (run / 'metrics.csv').open() as f:
            curves[dataset, experiment, seed] = list(csv.DictReader(f))
    if not rows:
        print('No hay corridas terminadas en runs_extras/.')
        return
    save_csv(out / 'metrics_by_seed.csv', rows)
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['experiment']), []).append(row)
    summary = []
    for (dataset, exp), group in groups.items():
        result = dict(dataset=dataset, experiment=exp, n=len(group))
        for m in METRICS:
            values = [r[m] for r in group]
            result[m+'_mean'] = statistics.mean(values)
            result[m+'_sd'] = statistics.stdev(values) if len(values)>1 else ''
        summary.append(result)
    save_csv(out / 'summary.csv', summary)
    base = {(r['dataset'], r['seed']): r for r in rows if r['experiment']=='arcface64'}
    paired = []
    for r in rows:
        b = base.get((r['dataset'], r['seed']))
        if b and r['experiment'] != 'arcface64':
            paired.append(dict(dataset=r['dataset'], experiment=r['experiment'], seed=r['seed'],
                               **{m: r[m]-b[m] for m in METRICS}))
    save_csv(out / 'paired_deltas.csv', paired)
    for dataset in sorted({r['dataset'] for r in rows}):
        for metric in ['loss', 'val_loss', 'val_acc']:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for (ds, exp, seed), curve in curves.items():
                if ds == dataset and seed == 'seed_0' and metric in curve[0]:
                    ax.plot([int(r['epoch']) for r in curve], [float(r[metric]) for r in curve], label=exp)
            if ax.lines:
                ax.set(xlabel='Época', ylabel=metric, title=f'{dataset}: {metric} (semilla 0)')
                ax.legend(); fig.tight_layout(); fig.savefig(out / f'{dataset}_{metric}.png', dpi=150)
            plt.close(fig)
    print(f'Reporte guardado en {out}')


if __name__ == '__main__':
    main()
