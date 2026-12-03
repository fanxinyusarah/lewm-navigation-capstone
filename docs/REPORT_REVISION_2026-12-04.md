**Report revision for coauthor review — 4 December 2026**

This revision makes the experiment comparisons and model definitions easier to assess. It is based on repository commit `293db2a` and preserves the reported experimental values. The [compiled PDF snapshot](report-previews/Capstone_Final_Complete_2026-12-04.pdf) is provided so the proposed report can be read before merging. It is a dated review artifact, not an automatically updated build.

The main document remains `report/Capstone_Final_Complete.tex`. Three new input files separate the model definition, protocol overview, and stride results. Together they add explicit loss reductions and a training diagram, distinguish the evaluation protocols, and present original, always-short, and image-triggered execution as the primary three-way comparison. The appendix fixes table headings and identifies empty ORB outputs as task-ID lists.

Evidence checked against the archived implementation:

| Clarification | Source |
|---|---|
| One-step loss, inverse loss, recursive targets, and first-five-frame SIGReg slice | [train_b1_multistep.py](../xf/nav_lewm/train_b1_multistep.py), [multistep_objective.py](../xf/nav_lewm/multistep_objective.py), [inverse head](../training/own_inverse_dynamics.py) |
| Original base/B1 cohort: epoch-100 checkpoints and 1,024 evaluation windows | [normalized_10k_eval.sbatch](../xf/nav_lewm/normalized_10k_eval.sbatch) |
| Earlier two-arm checkpoint audit: epochs 1, 3, 6, 10 and 1,024 windows | [multistep_checkpoint_audit.sbatch](../xf/nav_lewm/multistep_checkpoint_audit.sbatch) |
| Later three-arm rollout cohort: separate models and 20,000 windows | [train_b1_rollout4.sbatch](../xf/nav_lewm/train_b1_rollout4.sbatch), [summarize_rollout4.py](../xf/nav_lewm/summarize_rollout4.py) |
| Four-step candidate cost and single checkpoint used for the stride study | [planning_scores.py](../planning/planning_scores.py), [navigation_controls.py](../xf/nav_lewm/navigation_controls.py) |
| First-STOP outcomes versus full-trace diagnostics | [summarize_stride_stop.py](../xf/nav_lewm/summarize_stride_stop.py) |
| ORB recovered/added-false fields contain episode IDs | [summarize_pnp_fallback.py](../xf/nav_lewm/summarize_pnp_fallback.py) |

The different ordinary-B1 NMSE values are retained and assigned to their respective checkpoint cohorts. The two false stops followed by a later valid opportunity are described as a subset of the five false first STOPs. The remaining three are not assigned to a particular trace-based failure category without the per-task outputs. New No STOP counts are arithmetic complements of the existing correct and false counts: 332, 319, and 311 out of 400.

The effective observation encoder and predictor are defined without importing the older XYSC backbone/projector settings. Exact upstream XYT architecture details require the resolved external model configuration. The reported SIGReg coefficient of 0.09 is retained from the original report; the checked-in wrapper reads that coefficient from the external configuration. Raw numerical output archives are not included in this repository, so this revision verifies definitions and provenance rather than recomputing experimental means or intervals. No training or navigation experiment was rerun.

Validation completed:

- Full Tectonic/XeTeX build with Times New Roman: 45 pages. No missing references, duplicate labels, overfull/underfull boxes, or duplicate PDF page anchors were reported.
- Visual checks of the training diagram, protocol overview, stride outcomes, failure taxonomy, and repaired appendix table.
- All included TeX sources and cited bibliography entries resolve; the abstract contains approximately 149 words.
- `git diff --check` passed.
- The existing synchronization script successfully applied the revised `report/` to a temporary copy of the current Overleaf snapshot, including the three new input files. This did not publish to Overleaf.

Review and merge this branch through a pull request. The existing workflow publishes `report/` only after a merge into `main`; it does not publish this PDF snapshot in `docs/`.
