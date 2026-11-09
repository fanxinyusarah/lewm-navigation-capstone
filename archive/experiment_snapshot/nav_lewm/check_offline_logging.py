"""CPU-only real-W&B compatibility probe, with no model/data training."""
import argparse
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    from lightning.pytorch.loggers import CSVLogger, WandbLogger
    from train_nav import NavigationManager

    args.root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix='fresh-offline-', dir=args.root))
    csv = CSVLogger(save_dir=str(run), name='csv', version='')
    wb = WandbLogger(project='fxy-capstone-lewm', save_dir=str(run),
                     offline=True, log_model=False)
    wb.log_hyperparams({'compatibility_probe': True, 'seed': 3072, 'sigreg_weight': .09})
    # Exercise the real override/logger with exactly the fresh-run condition
    # that crashed upstream. Avoid constructing a training Manager or model.
    manager = object.__new__(NavigationManager)
    manager._trainer = SimpleNamespace(loggers=[csv, wb])
    manager._wandb_previous_dir = lambda logger: None
    manager._flatten_hydra_config = lambda: {}
    try:
        manager.init_and_sync_wandb()
        for logger in (csv, wb):
            logger.log_metrics({'probe/value': 1.0}, step=0)
            logger.save()
        assert wb.experiment.config['seed'] == 3072
    finally:
        csv.finalize('success')
        wb.finalize('success')
    assert (Path(csv.log_dir) / 'metrics.csv').is_file()
    assert list(run.rglob('*.wandb'))
    print('REAL_OFFLINE_LOGGING_PROBE_PASSED', run, flush=True)


if __name__ == '__main__':
    main()
