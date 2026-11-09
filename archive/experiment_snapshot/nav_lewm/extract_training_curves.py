"""Extract every logged training update and epoch means from existing CSVs."""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from summarize_action_study import SEEDS, TRAINING


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = {}
    for condition, (prefix, jobs) in TRAINING.items():
        output[condition] = {}
        for seed, job in zip(SEEDS, jobs):
            log = args.logs / f'{prefix}-{job}.out'
            clean = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text())
            paths = re.findall(r'(/home/xf810/\.cache/stable-pretraining/runs/[^\s]+?)/checkpoints/epoch=9-step=500\.ckpt', clean)
            if not paths:
                raise ValueError(f'Cannot locate CSV for {job}')
            source = Path(paths[-1]) / 'metrics.csv'
            rows = {}
            with source.open() as handle:
                for row in csv.DictReader(handle):
                    if row.get('fit/pred_loss'):
                        item = {'epoch': int(float(row['epoch'])), 'step': int(float(row['step']))}
                        for metric in ('pred_loss', 'sigreg_loss', 'loss'):
                            item[metric] = float(row[f'fit/{metric}'])
                        rows[(item['epoch'], item['step'])] = item
            updates = sorted(rows.values(), key=lambda v: (v['epoch'], v['step']))
            if len(updates) != 500:
                raise ValueError(f'Expected 500 logged training updates: {source}, found {len(updates)}')
            metrics = {}
            for metric in ('pred_loss', 'sigreg_loss', 'loss'):
                values = []
                for epoch in range(10):
                    group = [v[metric] for v in updates if v['epoch'] == epoch]
                    if len(group) != 50:
                        raise ValueError(f'Expected 50 updates in epoch {epoch}: {source}')
                    values.append(statistics.mean(group))
                metrics[metric + '_epoch'] = values
            output[condition][str(seed)] = {'source': str(source), 'updates': updates, 'metrics': metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(f'Extracted 15 models x 500 training updates to {args.output}')


if __name__ == '__main__':
    main()
