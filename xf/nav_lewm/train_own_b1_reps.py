"""Scene-split LeWorldModel training entrypoint for the navigation ablation.

Copy this file and the ``nav_lewm`` package into the official LeWM checkout on
Torch.  It intentionally mirrors the upstream ``train.py`` but makes only two
necessary changes:

1. train and validation use separately built, scene-disjoint HDF5 files rather
   than a random clip split;
2. token actions bypass continuous-action normalization and use TokenEmbedder.

The JEPA model, MSE future-latent objective, SIGReg, optimizer, and checkpoint
logic remain the official LeWM implementation.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import OmegaConf, open_dict

from nav_lewm.offline_logging import initialize_fresh_offline_wandb

from own_inverse_dynamics import InverseDynamics, inverse_loss
from module import SIGReg
from utils import SaveCkptCallback, get_column_normalizer, get_img_preprocessor


class NavigationManager(spt.Manager):
    """Keep upstream training intact, guarding its fresh-offline logging bug."""

    @rank_zero_only
    def init_and_sync_wandb(self):
        logger = next((item for item in self._trainer.loggers
                       if isinstance(item, WandbLogger)), None)
        if initialize_fresh_offline_wandb(self, logger):
            return
        return super().init_and_sync_wandb()


def lewm_forward(self, batch, stage, cfg):
    """Official LeWM objective, with an action-removed diagnostic control."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    sigreg_weight = cfg.loss.sigreg.weight

    if cfg.data.action_representation in {"continuous", "no_action"}:
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    # The no-action control preserves the LeWM predictor and its input shape,
    # but removes every action-dependent value before prediction.  It is not a
    # new action representation and cannot leak information through scaling or
    # a constant normalized action vector.
    if cfg.data.action_representation == "no_action":
        act_emb = torch.zeros_like(act_emb)
    prediction = self.model.predict(emb[:, :ctx_len], act_emb[:, :ctx_len])
    target = emb[:, n_preds:]

    output["pred_loss"] = (prediction - target).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    groups = {"disc": [4], "dbin": [3, 5, 7]}.get(cfg.b1_rep)
    output["inv_loss"] = inverse_loss(self.inverse_head, emb, batch["action"], groups=groups)
    output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"] + cfg.inverse_weight * output["inv_loss"]
    self.log_dict(
        {f"{stage}/{name}": value.detach() for name, value in output.items() if "loss" in name},
        on_step=True,
        sync_dist=True,
    )
    return output


def _load_dataset(spec, cache_dir):
    config = OmegaConf.to_container(spec, resolve=True)
    name = config.pop("name")
    return swm.data.load_dataset(name, transform=None, cache_dir=cache_dir, **config)


@hydra.main(version_base=None, config_path="/scratch/xf810/nav/le-wm-nav-action/config/train", config_name="lewm")
def run(cfg):
    if cfg.data.action_representation not in {"continuous", "discrete", "no_action"}:
        raise ValueError("data.action_representation must be continuous, discrete, or no_action")
    # The action ablation changes only the action encoder/representation.
    # Seed before dataset transforms and model construction so A0 and A1 have
    # matched stochastic initialization and loader order.
    pl.seed_everything(cfg.seed, workers=True)

    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    train_set = _load_dataset(cfg.data.dataset, cache_dir)
    val_set = _load_dataset(cfg.data.validation_dataset, cache_dir)

    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    # Fit normalization strictly on training scenes.  Integer token IDs must
    # remain unnormalised so Embedding receives valid vocabulary indices.
    for column in cfg.data.dataset.keys_to_load:
        if column == "pixels":
            continue
        if column == "action" and (cfg.data.action_representation == "discrete" or cfg.b1_rep in {"disc", "dbin"}):
            continue
        transforms.append(get_column_normalizer(train_set, column, column))
    transform = spt.data.transforms.Compose(*transforms)
    train_set.transform = transform
    val_set.transform = transform

    with open_dict(cfg):
        action_dim = train_set.get_dim("action") * cfg.data.dataset.frameskip
        if cfg.data.action_representation in {"continuous", "no_action"}:
            if action_dim != {"xy": 2, "xyt": 3, "xysc": 4, "disc": 4, "dbin": 15, "concat": 24}[cfg.b1_rep]:
                raise ValueError(
                    "unexpected action representation dimension "
                    f"[forward, left, heading], found {action_dim}"
                )
            cfg.model.action_encoder.input_dim = action_dim
        else:
            if action_dim < 1:
                raise ValueError(f"expected at least one discrete action token, found {action_dim}")
            # With frameskip > 1 the upstream reader preserves an ordered
            # dense token chunk, rather than discarding intermediate commands.
            cfg.model.action_encoder.input_dim = action_dim
            cfg.model.action_encoder.num_tokens = cfg.data.num_action_tokens

    seed_generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = torch.utils.data.DataLoader(
        train_set, **cfg.loader, shuffle=True, drop_last=True, generator=seed_generator
    )
    val_loader = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)

    world_model = hydra.utils.instantiate(cfg.model)
    optimizers = {
        "model_opt": {
            "modules": "model|inverse_head",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }
    data_module = spt.data.DataModule(train=train_loader, val=val_loader)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        inverse_head=InverseDynamics(cfg.embed_dim, action_dim, hidden_dim=512),
        forward=partial(lewm_forward, cfg=cfg),
        optim=optimizers,
    )

    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), cfg.get("subdir") or "")
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_source = os.environ.get("LEWM_FULL_RESUME_CHECKPOINT")
    if resume_source is None:
        with open(run_dir / "config.yaml", "w") as handle:
            OmegaConf.save(cfg, handle)
    elif not (run_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"Missing original training configuration in {run_dir}")

    # Upstream LeWM checkouts differ on whether a wandb block is present.
    # Logging is optional and must not prevent a local/slurm smoke run.
    wandb_cfg = cfg.get("wandb", {})
    csv_logger = CSVLogger(save_dir=str(run_dir), name="metrics", version="")
    logger = csv_logger
    if wandb_cfg.get("enabled", False):
        logger_config = dict(wandb_cfg.get("config", {}))
        logger_config.setdefault("save_dir", str(run_dir))
        wandb_logger = WandbLogger(**logger_config)
        wandb_logger.log_hyperparams(OmegaConf.to_container(cfg))
        logger = [csv_logger, wandb_logger]
    class SaveInverse(pl.Callback):
        def on_train_epoch_end(self, trainer, module):
            if trainer.is_global_zero:
                torch.save(module.inverse_head.state_dict(), run_dir / f"inverse_head_epoch_{trainer.current_epoch + 1}.pt")
    callbacks = [SaveInverse(), SaveCkptCallback(run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1)]
    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )
    checkpoint = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager_options = {}
    if resume_source is not None:
        checkpoint = Path(resume_source).resolve(strict=True)
        manager_options = {"weights_only": False}
    manager = NavigationManager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=checkpoint if checkpoint.exists() else None,
        **manager_options,
    )
    manager()


if __name__ == "__main__":
    run()
