"""LeWM two-step rollout ablation, retaining the original training entrypoint.

Run from the existing LeWM checkout with num_preds=2 and an explicit
multistep_weight. Weight zero is a matched five-frame one-step control.
"""
import torch
import train_nav

from multistep_objective import two_step_rollout_loss


def forward(module, batch, stage, cfg):
    if cfg.num_preds != 2 or cfg.data.action_representation != 'continuous':
        raise ValueError('this ablation requires continuous actions and num_preds=2')
    batch['action'] = torch.nan_to_num(batch['action'], 0.)
    output = module.model.encode(batch)
    latent, actions = output['emb'], output['act_emb']
    h = cfg.history_size
    pred = module.model.predict(latent[:, :h], actions[:, :h])
    one_step = (pred.float() - latent[:, 1:h + 1].float()).square().mean()
    two_step, _, _ = two_step_rollout_loss(module.model, latent, actions, h)
    regularizer = module.sigreg(latent.transpose(0, 1))
    total = one_step + cfg.loss.sigreg.weight * regularizer + cfg.multistep_weight * two_step
    if not torch.isfinite(total):
        raise ValueError('nonfinite loss')
    logs = {'loss': total, 'pred_loss': one_step, 'rollout2_loss': two_step,
            'sigreg_loss': regularizer}
    module.log_dict({f'{stage}/{k}': v.detach() for k, v in logs.items()},
                    on_step=True, sync_dist=True)
    return {**output, **logs}


if __name__ == '__main__':
    train_nav.lewm_forward = forward
    train_nav.run()
