"""Local compatibility guard; never modify shared stable-pretraining installs."""
import logging


def initialize_fresh_offline_wandb(manager, logger):
    """Handle only offline runs without an earlier W&B config to restore.

    Return False to preserve the upstream online/resume behavior. This helper
    changes neither model state nor the trainer's other initialization steps.
    """
    if logger is None:
        return False
    experiment = logger.experiment
    if not experiment.offline or manager._wandb_previous_dir(logger) is not None:
        return False
    # log_hyperparams has already stored the resolved experiment config.
    # A freshly created offline run is not evidence of a previous run.
    if not len(experiment.config.keys()):
        config = manager._flatten_hydra_config()
        if config:
            experiment.config.update(config)
    logging.getLogger(__name__).info(
        'Fresh offline W&B run: no previous config; retaining current hyperparameters')
    return True
