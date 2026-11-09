# LeWM Navigation: team collaboration

Research code for adapting an action-conditioned LeWorldModel to NavDP / Matterport3D trajectories and evaluating image-goal planning. This is a snapshot of Xinyu Fan’s experimental scripts, not a polished or fully portable package.

## What is included

- `nav_lewm/`: data conversion, action representations, B1-style inverse dynamics training, prediction evaluation, Habitat planning pilots, diagnostics and Slurm scripts.
- `nav_lewm/OWN_PIPELINE.md`: experiment history, scope, evidence and limitations. Later dated entries supersede older summaries.

## Important setup

The scripts were developed on NYU Torch and many explicitly reference `/scratch/xf810/`, `torch_pr_926_general`, cluster partitions and locally installed environments. They need path, account and environment changes before anyone else can run them. Data, model checkpoints, credentials, logs, figures and upstream repositories are **not included**. Install/access them separately according to their own terms. A complete portable environment specification has not yet been verified.

The training entrypoints use a separate checkout of [LeWorldModel](https://github.com/lucas-maes/le-wm) and its dependencies, including [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and stable-pretraining. The source dataset is InternData-N1 / NavDP MP3D; this repository does not distribute data or pretrained weights.

## Start here

1. Read `nav_lewm/OWN_PIPELINE.md` for the latest experiment context.
2. `train_own_b1_reps.py`, `own_inverse_dynamics.py` and `teammate_action_reps.py` implement the personal B1-style navigation training and action representations.
3. `evaluate_b1_rep.py`, `diagnose_b1_rep.py`, `planning_scores.py` and `mp3d_continuous_pilot.py` cover representative evaluation and planning experiments.
4. The other scripts include exploratory versions and Torch-specific submission scripts; consult the ledger before using them.

No claim is made that B1 or LeWM was invented here. Simulator results are preliminary and do not establish benchmark navigation performance.
