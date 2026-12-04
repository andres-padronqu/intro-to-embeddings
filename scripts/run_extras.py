"""Ejecuta los puntos extra con una partición fija para todas las semillas."""
import argparse
from pathlib import Path
from embeddings.config import Config
from embeddings.train import train

EXPERIMENTS = {
    'arcface64': {},
    'cosface64': {'loss': 'cosface'},
    'arcface32': {'embedding_dim': 32},
    'arcface128': {'embedding_dim': 128},
    'arcface256': {'embedding_dim': 256},
    'linear64': {'head': 'linear'},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['synthetic', 'fashion_mnist'], required=True)
    parser.add_argument('--experiments', nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    for seed in args.seeds:
        for name in args.experiments:
            out = Path('runs_extras') / args.dataset / name / f'seed_{seed}'
            if any(out.glob('*/test.json')):
                print(f'Ya completado: {out}')
                continue
            cfg = Config.from_yaml(f'configs/{args.dataset}.yaml', {
                **EXPERIMENTS[name], 'seed': seed, 'split_seed': 0,
                'device': args.device, 'num_workers': args.workers, 'out_dir': str(out),
            })
            print(f'\n--- {args.dataset} / {name} / seed {seed} ---')
            train(cfg)


if __name__ == '__main__':
    main()
