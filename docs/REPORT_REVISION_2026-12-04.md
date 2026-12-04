**Report revision for coauthor review — 4 December 2026**

This revision adds the completed XYSC autonomous-stop audit and paired stopping-threshold pilot to the report body, alongside the earlier clarifications of experiment comparisons and model definitions. It is based on repository commit `293db2a` and preserves the previously reported experimental values. The [compiled PDF snapshot](report-previews/Capstone_Final_Complete_2026-12-04.pdf) is provided so the proposed report can be read before merging. It is a dated review artifact, not an automatically updated build.

The main document remains `report/Capstone_Final_Complete.tex`. Four new input files separate the model definition, protocol overview, XYSC stopping experiments, and stride results. Together they add explicit loss reductions and a training diagram, distinguish the evaluation protocols, and present original, always-short, and image-triggered execution as a three-way comparison. The appendix fixes table headings, identifies empty ORB outputs as task-ID lists, and indexes the two added experiments.

Sections 4.5 and 4.6 now report both stopping experiments prominently, with updates to the abstract, introduction, protocol overview, conclusion, and references:

- The seven-scene actual-stop audit has 420 shared starts and three frozen models, giving 1,260 evaluations per termination mode. Correct-stop rates are 26.0%, 12.9%, and 4.0% for 1–2, 2–4, and 4–8 m starts. The table includes false stops, timeouts, reach, and SPL; the text distinguishes missed stopping opportunities from never reaching.
- The paired two-scene pilot has 60 shared starts and 180 model evaluations per threshold. Tightening from the original threshold to 0.75 or 0.50 times it lowers correct stopping from 30/180 (16.67%) to 26/180 (14.44%) and 22/180 (12.22%). Fewer false stops come with more timeouts. Paired transitions account for the four and eight lost successes.
- Both studies use frozen original XYSC B1 epoch-10 models and actual first-STOP success at geodesic distance strictly below 0.5 m. Their scene assignments and metrics are distinct from the later XYT/RGB-D 12 cm Euclidean study. The historical November 13 score of 24.8% is retained under its own protocol, with no claimed training improvement to 26.0%.

The [compact stopping evidence bundle](evidence/stop-experiments-2026-11-23/README.md), frozen for citation at commit `c117ed4`, provides episode tables, summaries, source hashes, protocol/checkpoint identities, and an executable metric verifier. The audit and pilot CSVs contain 1,260 and 540 rows respectively; all rows were checked against raw results, and 69 referenced raw-source hashes matched. The [manifest](evidence/stop-experiments-2026-11-23/manifest.json) identifies exact copies and the audit-summary curation. Large raw traces and model files remain outside this repository. Bootstrap intervals are retained from the archived audit, not regenerated; the two-scene threshold result remains descriptive.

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

The effective observation encoder and predictor are defined without importing the older XYSC backbone/projector settings. Exact upstream XYT architecture details require the resolved external model configuration. The reported SIGReg coefficient of 0.09 is retained from the original report; the checked-in wrapper reads that coefficient from the external configuration. For the prior XYT results, raw numerical output archives remain external, so their means and intervals were not recomputed. For the two added XYSC studies, aggregate rates, SPL, failure counts, seed standard deviations, and paired transitions were recomputed from the included episode rows. No training or navigation experiment was rerun.

Validation completed:

- Full Tectonic/XeTeX build with Times New Roman: 49 pages. The final log has no missing references, duplicate labels, overfull/underfull boxes, or duplicate PDF page anchors.
- Visual checks of the expanded protocol overview, both new stopping tables, and the experiment index, in addition to the earlier checks of the training diagram, stride outcomes, failure taxonomy, and repaired appendix table.
- All included TeX sources and cited bibliography entries resolve; the abstract contains approximately 178 words in six sentences.
- The bundled Python metric verifier passes; an independent review confirms the new numbers, evaluation units, and limits of interpretation.
- `git diff --check` passed.
- The existing synchronization script successfully applied the revised `report/` to a temporary copy of the current Overleaf snapshot, including all four new input files. This did not publish to Overleaf.

Review and merge this branch through a pull request. The existing workflow publishes `report/` only after a merge into `main`; it does not publish this PDF snapshot in `docs/`.
