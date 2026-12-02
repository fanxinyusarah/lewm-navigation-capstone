"""Exercise the logging-only workaround without requiring Torch or W&B."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from nav_lewm.offline_logging import initialize_fresh_offline_wandb


class OfflineLoggingTest(unittest.TestCase):
    def manager(self, previous=None):
        return SimpleNamespace(_wandb_previous_dir=Mock(return_value=previous),
                               _flatten_hydra_config=Mock(return_value={'seed': 3072}))

    def test_fresh_offline_keeps_existing_hyperparameters(self):
        manager = self.manager()
        config = {'loss': {'sigreg_weight': .09}, 'seed': 3072}
        logger = SimpleNamespace(experiment=SimpleNamespace(offline=True, config=config))
        self.assertTrue(initialize_fresh_offline_wandb(manager, logger))
        self.assertEqual(config, {'loss': {'sigreg_weight': .09}, 'seed': 3072})
        manager._flatten_hydra_config.assert_not_called()

    def test_fresh_offline_populates_empty_config(self):
        manager = self.manager()
        config = {}
        logger = SimpleNamespace(experiment=SimpleNamespace(offline=True, config=config))
        self.assertTrue(initialize_fresh_offline_wandb(manager, logger))
        self.assertEqual(config, {'seed': 3072})

    def test_wandb_config_supports_keys_but_not_len(self):
        class ConfigLike:
            def __init__(self):
                self.values = {}

            def keys(self):
                return self.values.keys()

            def update(self, values):
                self.values.update(values)

        config = ConfigLike()
        logger = SimpleNamespace(experiment=SimpleNamespace(offline=True, config=config))
        self.assertTrue(initialize_fresh_offline_wandb(self.manager(), logger))
        self.assertEqual(config.values, {'seed': 3072})

    def test_existing_offline_run_delegates_to_upstream(self):
        manager = self.manager(Path('/previous/run'))
        config = {}
        logger = SimpleNamespace(experiment=SimpleNamespace(offline=True, config=config))
        self.assertFalse(initialize_fresh_offline_wandb(manager, logger))
        self.assertEqual(config, {})
        manager._flatten_hydra_config.assert_not_called()

    def test_online_run_delegates_without_resume_lookup(self):
        manager = self.manager()
        logger = SimpleNamespace(experiment=SimpleNamespace(offline=False, config={}))
        self.assertFalse(initialize_fresh_offline_wandb(manager, logger))
        manager._wandb_previous_dir.assert_not_called()

    def test_no_wandb_logger_delegates(self):
        manager = self.manager()
        self.assertFalse(initialize_fresh_offline_wandb(manager, None))
        manager._wandb_previous_dir.assert_not_called()


if __name__ == '__main__':
    unittest.main()
