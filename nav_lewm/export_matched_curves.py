"""Export the 12 completed matched-v2 CSVs, preserving exact provenance."""
import argparse
import csv
import hashlib
import math
import shutil
from pathlib import Path
import json
import statistics


SEEDS = (3072, 3073, 3074)
RUNS = {
    'A0': ('continuous', 'genv2_seq_formal', (20782982, 20782985, 20782988)),
    'A1': ('discrete', 'genv2_seq_formal', (20782983, 20782986, 20782989)),
    'A3': ('continuous', 'genv2_formal', (20719351, 20719354, 20719358)),
    'A2': ('no_action', 'genv2_formal', (20719352, 20719356, 20719359)),
}
METRICS = ('pred_loss', 'sigreg_loss', 'loss')


def parse_csv(source):
    updates, validation = {}, {}
    with Path(source).open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row.get('fit/pred_loss'):
                epoch, step = int(float(row['epoch'])), int(float(row['step']))
                item = {'epoch': epoch, 'step': step}
                item.update({metric: float(row[f'fit/{metric}']) for metric in METRICS})
                if not all(math.isfinite(item[m]) for m in METRICS):
                    raise ValueError(f'nonfinite training loss: {source}')
                key = (epoch, step)
                if key in updates and item != updates[key]:
                    raise ValueError(f'conflicting duplicate training update: {source}')
                updates[key] = item
            for metric in METRICS:
                if row.get(f'validate/{metric}_epoch'):
                    epoch = int(float(row['epoch']))
                    value = float(row[f'validate/{metric}_epoch'])
                    if not math.isfinite(value):
                        raise ValueError(f'nonfinite validation loss: {source}')
                    # Any sanity entry precedes actual validation of epoch 0.
                    validation.setdefault(epoch, {})[metric] = value
    updates = sorted(updates.values(), key=lambda x: (x['epoch'], x['step']))
    if len(updates) != 500 or [r['step'] for r in updates] != list(range(500)):
        raise ValueError(f'expected all 500 ordered updates: {source}')
    if set(validation) != set(range(10)) or any(set(v) != set(METRICS) for v in validation.values()):
        raise ValueError(f'expected all 10 validation epochs and all losses: {source}')
    train_means = {metric: [] for metric in METRICS}
    for epoch in range(10):
        rows = [r for r in updates if r['epoch'] == epoch]
        if len(rows) != 50:
            raise ValueError(f'expected exactly 50 updates in epoch {epoch}: {source}')
        for metric in METRICS:
            train_means[metric].append(statistics.mean(r[metric] for r in rows))
    return {'updates': updates, 'train_epoch_means': train_means,
            'seen_val_epoch': {metric: [validation[e][metric] for e in range(10)] for metric in METRICS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-root', type=Path, required=True)
    parser.add_argument('--checkpoint-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'refusing to overwrite {args.output}')
    data = {'seeds': list(SEEDS), 'epochs': 10, 'updates_per_epoch': 50,
            'validation': 'first 10 seen-validation batches per epoch (not full validation)',
            'loss': 'all-position prediction MSE + 0.09 SIGReg; SIGReg plotted unweighted',
            'runs': {}}
    copies = []
    for label, (condition, prefix, jobs) in RUNS.items():
        data['runs'][label] = {}
        for seed, job in zip(SEEDS, jobs):
            run_dir = Path((args.index_root / str(job)).read_text().strip())
            if not run_dir.is_absolute() or 'stable-pretraining/runs/' not in str(run_dir):
                raise ValueError(f'unexpected registry path: {run_dir}')
            source = run_dir / 'metrics.csv'
            parsed = parse_csv(source)
            config = args.checkpoint_root / f'{prefix}_{condition}_s{seed}_{job}' / 'config.yaml'
            if not config.is_file():
                raise FileNotFoundError(config)
            parsed.update({'job': job, 'source_csv': str(source), 'source_config': str(config),
                           'source_csv_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                           'local_csv': f'raw/{label}_s{seed}.csv',
                           'local_config': f'configs/{label}_s{seed}.yaml'})
            data['runs'][label][str(seed)] = parsed
            copies.extend([(source, parsed['local_csv']), (config, parsed['local_config'])])
    # Do not publish an incomplete export if any run fails validation above.
    args.output.mkdir(parents=True)
    (args.output / 'raw').mkdir()
    (args.output / 'configs').mkdir()
    for source, destination in copies:
        shutil.copyfile(source, args.output / destination)
    (args.output / 'curves.json').write_text(json.dumps(data, indent=2) + '\n')
    print(f'EXPORTED 12 models x500 updates, x10 validation epochs: {args.output}', flush=True)


if __name__ == '__main__':
    main()
