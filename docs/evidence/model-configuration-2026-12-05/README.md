# Configuration evidence for the report

This bundle supports the report's comparison of the original XYSC B1 stopping checkpoints and the later XYT rollout/stride models. It documents two training recipes; values from one recipe must not be assigned to the other.

The three YAML files are exact copies of the XYSC configurations collected with the November 23 stopping audit. Their SHA-256 values match the configuration hashes in the [stopping evidence](../stop-experiments-2026-11-23/autonomous-stop/summary.json). The [manifest](manifest.json) ties each configuration to its audited epoch-10 checkpoint. The files differ only in seed and run name.

Verified XYSC settings are: 224 × 224 input, four-dimensional XYSC actions, history 3, four-frame training windows, a ViT-tiny encoder with 14-pixel patches and no pretraining, latent dimension 192, and batch size 128. The autoregressive predictor has depth 6, 16 attention heads, head dimension 64, MLP dimension 2048, and dropout 0.1. Both projectors use 192 → 2048 → 192 with BatchNorm. The optimizer configuration is AdamW with learning rate 0.00005 and weight decay 0.001. The checkpoints are epoch 10; the manifest's maximum logged step of 10019 is not treated as proof of exactly 10000 optimizer updates.

The later XYT configuration is only partially recoverable from the archived source. At repository commit [b1bfc6b](https://github.com/fanxinyusarah/lewm-navigation-capstone/tree/b1bfc6bf54b0089cc4eee705848057ecb2845d55), these files establish the listed settings:

| Source | Evidence |
|---|---|
| [train_b1_rollout4.sbatch](../../../xf/nav_lewm/train_b1_rollout4.sbatch) | Three seeds per objective; 10 epochs × 1000 batches; batch size 32; four future frames for all three arms; rollout weights 0 / 0.1 / 0.1 |
| [train_b1_multistep.py](../../../xf/nav_lewm/train_b1_multistep.py) | XYT actions and history 3; recursive objective and target slicing |
| [train_own_b1_reps.py](../../../training/train_own_b1_reps.py) | Three action dimensions; model, training image size, and optimizer are instantiated from the external Hydra configuration |
| [run_navigation_controls.py](../../../xf/nav_lewm/run_navigation_controls.py) | Evaluation preprocessing uses 224 × 224 input, distinct from the 480 × 270 simulator sensor image |
| [navigation_controls.py](../../../xf/nav_lewm/navigation_controls.py) | The stride study uses the epoch-10 control checkpoint from seed 3072 |
| [own_inverse_dynamics.py](../../../training/own_inverse_dynamics.py) | Two 512-unit hidden layers with GELU in the inverse head |

The XYT wrapper depends on an external model configuration under the training checkout. Its resolved encoder/predictor architecture, latent dimension, optimizer parameters, and training input size were not found in this report archive. The report explicitly marks these fields as requiring that resolved configuration. In particular, the separate policy head's hidden dimension of 192 is not evidence for the XYT world model's latent dimension, and the 224-pixel evaluation preprocessing alone does not prove the training input size.

The reported XYT SIGReg coefficient of 0.09 is retained from the original report. The archived training wrapper reads it from the external configuration; it was not independently recovered from an XYT run configuration during this revision. No training was rerun.
