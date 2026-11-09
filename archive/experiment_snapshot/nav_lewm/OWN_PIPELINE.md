# Xinyu's reproducible navigation world-model pipeline

> Reading guide: the opening sections below are an early project snapshot and
> contain historical statuses. For a current overview, start with
> [Experiment status](../../../docs/EXPERIMENTS.md), then consult the dated entries
> below. Do not treat an old job submission or planned task as current status.

This is an independently runnable project chain for the team's capstone. It
reuses the public LeWM backbone and prior inverse-dynamics idea; it does not
claim either was invented here. The teammate's B1 results are separate until
checkpoint, training configuration, data split and evaluation are matched.

## Objective

Train an action-conditioned latent world model on NavDP/MP3D trajectories,
measure whether actions affect prediction, then test whether a controller can
use the predictions to move toward an image goal. Continuous pose-derived
actions are first; semantics and discrete trajectory generation are later.

## Data and splits

- Source: InternData-N1 v0.1-full, NavDP Matterport3D D435i, 68 scene archives
  verified by SHA-256. Our recorded scene-level split has 54/7/7 scenes,
  seed 3072; its test split remains reserved. Teammate's split differs or is
  not fully verified; do not treat numbers from the two splits as paired.
- Converted stride-4 and stride-8 HDF5 data are under
  `/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f4` and `full_f8`.
  Actions are pose-derived relative xy and heading, not measured velocity
  commands; frame interval in seconds is unknown. Use train-only normalization.
- Conversion and audits: `build_mp3d_waypoint.py`, `mp3d_stride_convert.sbatch`,
  `audit_mp3d_actions.py`, `check_teammate_action_geometry.py`. A comparison on
  sampled trajectories found an axis mapping to the teammate's convention;
  this does not calibrate the Habitat simulator's axes or time interval.

## Models

1. Baseline: `train_nav.py` and `mp3d_stride_train.sbatch`; official LeWM
   backbone, one-step latent MSE and SIGReg. Existing 500-update stride-8
   models use seeds 3072, 3073 and 3074.
2. Our independently implemented B1-style variant:
   `own_inverse_dynamics.py`, `train_own_b1.py`, `train_own_b1.sbatch`. Predict
   normalized action[t] from adjacent latents, add inverse MSE with weight 1,
   and retain future MSE and SIGReg. Own code, shared pre-existing idea. Jobs
   21707158 (smoke) and 21707159 (500-update train after smoke) were submitted;
   check status and loss/checkpoints before claiming completion.
3. For fair comparison, use the same train/validation scenes, representation,
   normalization, sampling, seeds and optimizer budget. Do not compare raw
   latent MSE across separately trained encoders without a common metric.

## Evaluation

- Prediction: fixed validation anchors, matched vs shuffled action, copy-last,
  one- and multi-step MSE, latent dispersion/effective rank, training curves.
  Use `evaluate_mp3d_rollout.py`, `evaluate_stride_aligned.py`, and
  `evaluate_mp3d_xy.py` as appropriate; verify model paths and horizons.
- Planning-oriented diagnostic: `evaluate_goal_ranking.py` compares the
  recorded candidate with alternatives; this is not navigation success.
  Existing baseline stride-8 500/3,000-update results use 1,024 validation
  windows and three seeds. The two models need matched evaluation before
  claiming an inverse-dynamics gain. No B1 planning result is established.
- Simulator: `habitat_bridge.py`, `planning_scores.py`, and
  `habitat_closed_loop_smoke.py` support an apartment-scene infrastructure
  pilot. Jobs 21706794/21706795 are the 2/20-episode chain. This single test
  scene is not MP3D; short straight goals, approximate candidate actions and
  uncalibrated simulator-to-data geometry preclude benchmark claims.

## Remaining work

1. Inspect B1 smoke and full training outputs, fix verified failures, and
   save config, model checkpoint, inverse-head checkpoint and loss curves.
2. Evaluate own B1 and baseline under the same held-out validation protocol,
   including shuffled actions and multi-step rollout. Repeat seeds before
   describing trends as stable; reserve held-out test scenes.
3. Inspect the closed-loop pilot's trajectories and actual pose deltas; test
   frame, turn and action timing alignment, collision handling, and reset
   equivalence. Fix and re-evaluate before interpreting task metrics.
4. Establish access to usable MP3D simulation scene meshes. Run paired
   model/random or other simple baselines on fixed start-goal episodes;
   report distance, collisions, success, and model/seed uncertainty.
5. Integrate teammate B1 only if shared or faithfully replicated with matched
   split and preprocessing. Consider semantics only after planning baseline.

The dated `README.md` is the experiment ledger; job states and outputs must be
verified on Torch rather than inferred from this document.
# 2026-11-04: action geometry and longer-budget follow-up

## 2026-11-05: quota failure and scratch-only recovery

## 2026-11-06: recovery results

### Continuous-control follow-up

- Online threshold stop 22304424–427 completed. Matched prior 60 start/goal
  positions each scene. B1 seed 3072: JF 2/60 final within .12 m, latent stop
  33/60, stopped >=.3 m away 23/60; jtcx 3/60, stopped 34/60, false stop
  >=.3 m 24/60. Random-with-same-B1-encoder threshold: 5/60 and 6/60.
  Horizon timeouts included in success counts. This simple fixed threshold
  underperforms GT-stop pilots 30/60 and 24/60 in this provisional setup;
  random trajectories may differ as stopping changes RNG consumption. GT
  measured action histories and goal selection persist; no image-only claim.

- Online latent-threshold stopping submitted: JF smoke 22304424 gates 22304425;
  jtcx smoke 22304426 gates 22304427. B1 seed 3072 only; fixed threshold
  .0119815394282341 selected on Z6. Stop when observed-goal MSE is <= threshold
  or at six-step budget, not on GT distance; GT remains in goal construction,
  measured-action history and offline scoring. Both methods use the same
  encoder threshold; baselines with separate encoders require calibration.
  Same deterministic goal set as earlier pilots, not a fresh dataset. Tests
  are preliminary and do not establish deployment-ready image-only navigation.

- Stop diagnostics 22296394–397 completed. Using B1 seed 3072 model steps,
  a threshold .01198154 was selected on Z6 only by maximizing near/far
  balanced accuracy (near <.12m, far >=.30m). On JF: 30 near/193 far,
  near recall 46.7%, far false-positive 20.2%; on jtcx 24 near/217 far,
  near recall 66.7%, far false-positive 24.0%. Intermediate distances excluded,
  observations correlate within episodes, trajectories use oracle stopping,
  one model seed. These are offline frame diagnostics, not online stop-policy
  success/episode false-stop rates; no test-scene data used.

- Seed 3072 per-scene failure analysis (60 matched goals, GT stopping): B1
  fails Z6/JF/jtcx with mean final distances .667/.618/.708 m; random failures
  .511/.490/.523 m. B1 succeeds more often, but on its failures is farther;
  this explains mixed averages descriptively, not causally.
- B1 seed 3072 stop-signal logging submitted for independent scenes JF and
  jtcx: smoke 22296394 -> audit 22296395, smoke 22296396 -> audit 22296397.
  Choose any threshold using the prior Z6 data only and evaluate separately
  per new scene; trajectory generation still uses GT stopping, observations
  are correlated, and test set remains untouched. scratch_env.sh is sourced.

- JF19 and jtcx validation pilot chains completed. Each scene used identical
  60 starts/goals across six models. JF19 B1 success 30/32/29, control
  30/28/29, random 21; jtcx B1 24/31/29, control 26/32/32, random 20.
  Random mean final distances .344/.374 m, generally lower than model means;
  report mixed metrics and preserve oracle stopping/provisional scene caveats.
  Calibration shortened-fraction ranges 7% and 9–12%, respectively.

- Both JF19 and jtcx validation galleries visually inspected: broadly upright
  rooms, with scan gaps and near-wall views; this alone does not certify action
  coordinates, calibration, navmesh or imagery domain. Each scene now has
  motion calibration and 2-episode smoke gating six 60-episode B1/control
  multi-seed pilots with random baseline. Jobs and dependencies recorded in
  `/scratch/xf810/lewm_data/b1_geometry_audit/more_pilots_manifest.txt`.
  This is provisional validation, with GT-based stopping and selected goals;
  checks being successful do not automatically establish scientific validity.

- Two additional validation scene conversion/load/gallery chains
  22184733/734/735 and 22184736/737/739 completed. JF19 gallery visually
  reviewed: upright rooms but near-wall viewpoints and scan gaps; jtcx gallery
  still requires visual review. This does not certify calibration/navmesh.
- Stop-signal diagnostic 22184930/931/932 completed in Z6 scene. In B1 model
  trajectories, for 28 observed steps <.12m vs 202 steps >=.3m, median target
  latent MSE .00711 vs .04141, pairwise AUC .763. Control medians .00763 vs
  .04706 and AUC .832 (27 near, 202 far). Same-episode steps correlated,
  oracle GT stopping and selected goals; descriptive only, not validated
  stopping accuracy or threshold. Results do not establish B1 superiority.

- Additional held-out validation scenes JF19kD82Mey and jtcxE69GiFV:
  conversion jobs 22184733/736 running, then navmesh/load checks 22184734/737
  and 12-view galleries 22184735/739. These are provisional asset checks;
  visually verify each before submitting planning runs. Test scenes remain held out.
- Validation-scene latent stopping-signal diagnostic: smoke 22184930 gates
  60-episode B1/control jobs 22184931/932. Logs observed-goal latent MSE and
  simulator distance at each step; existing GT-based stopping remains, so
  no claim of an image-only policy or unbiased threshold evaluation. All
  artifacts use scratch_env.sh. Submitted; no outcomes yet.

- Validation scene Z6MFQCViBuw: calibration 22152917, smoke 22152920 and
  all six pilots completed. All six used identical 60 starts/goals. B1 success
  28/33/31 and mean final distances .402/.365/.357 m; zero-inverse control
  27/27/31 and .394/.415/.375 m; random 20 and .363 m. At 100 sampled
  calibration locations per command, median yaw -10/0/+10 degrees and 7–8%
  shortened displacement. Preliminary single-scene results, with privileged
  GT stopping, selected reachable episodes, provisional navmesh and unverified
  camera/time correspondence. Not statistically established superiority.

- Provisional validation-scene Z6MFQCViBuw continuous planner submitted:
  motion calibration 22152917 and 2-episode interface smoke 22152920 gate
  six 60-episode pilots (B1 seeds 3072/1/2: 22152923/924/925; controls:
  22152928/929/931). Same candidate grid and deterministic generation as
  existing controller, with per-episode random candidate baseline. All were
  pending at submission. Recomputed navmesh and image domain, temporal and
  camera axes have not been certified; this is provisional validation only.
  Calibration completion is a technical gate, not automatic certification.

- Unrotated comparison 22052388/389/391 completed. Gallery reviewed: most
  views now have plausible upright rooms and floors, though holes/near-wall
  viewpoints remain. Better visual orientation does not verify metric scale,
  image intrinsics, trajectory axes, navmesh connectivity, or fairness.
- XYT validation offline goal ranking 22052444–449 completed (1024 windows,
  nine candidates): B1 top-1 15.82/15.43/15.33%, control 16.02/17.38/17.68%,
  nominal random 11.11%. Window overlap and alternative feasibility limit
  inference; no closed-loop generalization or statistical claim.

- Gallery 22051850 completed and was visually inspected: many rendered views
  show ceiling-like surfaces, holes, or near-wall geometry. The converted
  mesh audit's Y bounds (-2.99 to 12.14) do not match sampled navmesh Y values
  down to -19.94. Do not use that navmesh as a validated test environment.
  Double axis conversion is a hypothesis, not yet an established cause.
- Created unrotated OBJ-to-GLB comparison. Conversion 22052388 succeeded;
  navmesh/render smoke 22052389 and 12-view gallery 22052391 are dependent.
  Inspect bounds and images before running held-out-scene planning.
- Submitted held-out validation image-goal ranking with recorded two-step
  actions versus eight shuffled sequences: smoke 22052443 gates XYT B1 and
  controls across three seeds, 22052444–22052449. This is offline ranking,
  not evidence of physical navigation success; alternate trajectories are not
  necessarily feasible or uniquely wrong. All use scratch_env.sh.

- Trajectory audit for seed 3072: identical 60 training-scene episodes have
  initial distance ~.792 m. Short-range model final mean .381 m, wide .723 m;
  wide 44/60 versus short 31/60 had a previously visited point >.05 m closer
  than the final point. Actual displacement <90% of requested in 24.8% of
  wide model steps vs 16.6% short; shortening is not proof of collision.
  Goal distance and stopping use simulator state, so success is privileged.
- Validation rendering gallery job 22051850 submitted to inspect 12 navmesh
  points before any validation-scene benchmark; pending at last check.

- Wide-action training-scene pilots 22049752–22049758 completed. With .25/.35 m
  candidate movements, B1 success counts across seeds were 14/14/13 of 60,
  controls 16/17/12, random 14; mean final distances respectively .723–.787,
  .720–.775, random .685 m. Earlier .15/.25 m B1 was 25/25/25, but different
  control grids affect random policy and overshoot; not a calibrated velocity
  test. Goal lengths/step budget and candidate feasibility need further audit.
- Validation-scene conversion 22049982 and provisional Habitat load/navmesh
  22049983 completed. RGB frame and provisional navmesh exist in scratch. The
  assumed rotation, scale, visual quality and training-camera alignment have
  not been verified, so this is not yet a valid held-out planning result.

- Subsequent planner audit: train stride-8 displacement median .2944 m,
  5–95% .2368–.3630 m. Original .15 m commands are unusually short; this
  supports testing .25/.35 m, not a claim of cause for poor planning.
- Wide-candidate smoke 22049752 is running; if successful, paired 60-episode
  B1/control three-seed pilots 22049753–22049758 run automatically, reusing
  previous scene and generated episodes. These are training-scene tests only.
- Validation scene inventory identified Z6MFQCViBuw with OBJ, MTL and textures
  but no ready navmesh. CPU conversion job 22049982 running; provisional Habitat
  load, render and navmesh test 22049983 depends on success. The conversion
  assumes a -90° X rotation; visual/camera/scale/frame validation is required
  before a validation-scene planning experiment. Outputs stay in scratch.

- Prepared wide-candidate pilot locally (`mp3d_wide_*` and
  `submit_wide_pilot.sh`): .25/.35 m forward distances, same turn choices,
  matched model seeds and 60-episode protocol. Short smoke gates full jobs.
  Not uploaded or submitted yet: Torch authentication was unavailable.
  Values still need to be checked against the full training-action audit; this
  is a sampled displacement experiment, not calibrated continuous velocity.

- Follow-up submitted: planner input distribution audit 22032977 compares
  nominal .15/.25 m and -10/0/+10 degree commands to train-only XYT action
  statistics; validation-scene archive inventory 22032978 inspects the first
  held-out validation scene without extraction or test-set access. Both source
  scratch_env.sh. Submission confirmed; check state and outputs before claims.
- Audit 22032977 completed: about 85.4% of nonterminal training actions have
  displacement >= 0.25 m; about 24.0% have absolute yaw >= 10 degrees. The
  .25 m ±10 degree commands are approximately 2 standard deviations in the
  lateral component. Candidate frequency alone does not validate sim axes,
  timing, camera, or joint action distributions. Validation inventory 22032978
  was still running at last check.

- Completed six 60-episode same-scene XYT pilots 21985061–21985066: B1
  successes 25/25/25, control 21/28/22, identical random 19/60. Mean final
  distances B1 .381/.396/.387 m, controls .408/.367/.395 m, random .353 m.
  Episodes are matched/reused, not 180 independent scenes; no significance or
  navigation superiority claim, and outcomes have mixed metrics.
- Eight-step evaluation 21985161–21985167 succeeded, 1024 windows per model.
  B1 matched/copy MSE ratio at step 1 spans .850–.864, step 8 .951–.995;
  shuffled-action increase at step 8 spans 7.90–9.22%. Windows differ from
  three-step evaluation; ratios across independently learned latents need care.

- Continuous pilot smoke and 20-episode pilots 21984022–21984024 completed.
  B1 model/random 7/20 and 5/20; control model/random 6/20 and 5/20.
  These are same training-scene infrastructure pilots, not significance or
  held-out benchmark results.
- Expanded matched continuous pilots for XYT B1 and control across three
  seeds, 60 episodes each: jobs 21985061–21985066. These reuse the same scene
  and deterministic episode generation; the first 20 overlap the earlier pilot.
- Eight-step validation feature prediction and shuffled-action comparison:
  smoke 21985161, full jobs 21985162–21985167 gated on smoke. These use
  11-frame windows, so their sample set differs from the earlier 3-step study.
  All jobs source scratch_env.sh. At submission the six pilots were running and
  the rollout smoke was pending the per-user GPU limit.

- Submitted MP3D training-scene controller smoke 21984022, followed only on
  success by B1 21984023 and matched control 21984024. Uses 36 candidate
  two-step sequences from distances .15/.25 m and yaw -10/0/+10 degrees,
  with random-candidate comparison and actual motion logged. Jobs were pending
  at submission, so compatibility and results are not yet verified.
- This is a sampled grid over continuous-valued commands, not optimization
  over continuous controls. Simulator uses turn-then-move, not a calibrated
  unicycle arc; no timestamps or velocities inferred from trajectory frames.
  Train-scene interface pilot only; camera/domain alignment still unverified.
- Preserve scratch_env.sh settings. Semantic supervision and re-generated
  discrete trajectories are later work, after the continuous pipeline.

- Loss audit, seed 3072: XYT B1 mean prediction loss across the first/last
  50 training updates .1971/.0423; validation epoch 1/30 .0595/.0211.
  DBIN B1 training .2043/.0438, validation .0816/.0263. The validation
  SIGReg value remains around 30 versus training around 1.4 near the end;
  its train/eval behavior requires investigation before interpretation.
  XYT inverse loss (first/last 50 training updates) .7677/.7412 and DBIN
  1.5515/1.5238 change little; this does not establish successful inverse
  dynamics learning. Controls compute the head loss but weight it zero.

- Four scratch sanity checks and all twelve 3,000-update XYT/DBIN B1 and
  zero-inverse controls completed, as did their evaluation and diagnostics.
  Three-seed average matched/copy MSE at +8/+16/+24 frames: XYT B1
  .8338/.8742/.9061; XYT control .8426/.8789/.9121; DBIN B1
  .8513/.8822/.9124; DBIN control .8500/.8865/.9192. At +24 frames,
  shuffle-relative increase: XYT B1/control 6.81%/6.79%, DBIN B1/control
  5.01%/4.85%. These are small samples/seed means, not established superiority.
- Training-scene MP3D paired pilot: B1 model 8/20 vs random 9/20; zero-inverse
  model 7/20 vs random 9/20. These are preliminary interface tests in a single
  training scene, without calibrated timing/camera conventions and without
  held-out generalization; not evidence of benchmark navigation performance.
- Logs and manager run directories for recovery jobs were configured on
  scratch. No jobs were active at the time of the status check.

- Long B1 jobs 21860322/325/329/332 and 21860665/681 failed, as did the six
  long controls. Logs identify home disk quota exceeded while the independent
  stable-pretraining manager wrote its run directory under
  `~/.cache/stable-pretraining`. Dependent evals and pilots were cancelled.
  Existing partial checkpoints were retained; they are not full 3,000-update
  results. Do not count these jobs as completed experiments.
- User requires future logs, temporary files and caches on scratch. The shared
  `scratch_env.sh` sets `SPT_CACHE_DIR`, `XDG_CACHE_HOME`, `HF_HOME`,
  `TORCH_HOME`, `MPLCONFIGDIR`, `WANDB_DIR`, and per-job `TMPDIR` under scratch.
  All current recovery train/eval/diagnostic/planning scripts source it before
  importing libraries. `stable_pretraining._config.get_config().cache_dir`
  was verified to resolve to `/scratch/xf810/lewm_cache/stable_pretraining`.
  Apply this policy explicitly to every future Slurm script; setting only
  STABLEWM_HOME does not control the stable-pretraining manager.
- The old long experiments have been resubmitted from scratch, with short
  sanity checks gating each rep and objective. Check jobs 21906972/973/996/997
  before claiming the fix works on compute nodes. Full details and dependencies:
  `/scratch/xf810/lewm_data/b1_geometry_audit/recovery_nov05_manifest.txt`.
- MP3D archive inventory 21860684 completed: 90 scene IDs with OBJ assets; no
  GLB or navmesh detected, so simulator-ready Habitat scene coverage remains
  unverified. MP3D example planning bridge smoke 21860685 completed on two
  training-scene episodes, but is not a valid planning benchmark.

## Overnight queue follow-up

- Expanded XYT and DBIN B1 to three seeds each (3072, 1, 2), all 3,000
  updates. New seed-2 training jobs: 21860665 and 21860681; the first four
  are recorded below.
- Added matched inverse-weight-zero controls for the same two representations,
  three seeds, data and budget. Short control-entry checks 21860628 (XYT) and
  21860668 (DBIN) gate each corresponding control-training chain. Each full
  control run gates its evaluation and diagnostics. These controls still
  instantiate an inverse head but multiply its loss by zero.
- MP3D Scene-N1 archive inventory job 21860684 reads file names only. MP3D
  training-scene controller smoke 21860685 gates B1 and control paired pilots
  21860686 and 21860687, also dependent on the corresponding training jobs.
  They are preliminary training-scene interface pilots: simulator/time/camera
  convention is not fully validated; no held-out navigation claim is allowed.
- Full job IDs and dependencies are in
  `/scratch/xf810/lewm_data/b1_geometry_audit/overnight_nov04_manifest.txt`.
  Immediately after submission the inventory was running and GPU jobs were
  pending. Queueing is not evidence that any experiment has succeeded.

- Scene-N1 MP3D archive downloaded with SHA-256 matching the repository; full
  scene coverage and Habitat compatibility remain to be inspected. The separate
  official MP3D training-example GLB and navmesh render successfully.
- Job 21859939 compared 20,000 sampled stride-8 transitions per train and
  validation split with compositions of the original eight per-frame motions.
  The 99th-percentile XY disagreement was below 2.4e-8 m, maximum yaw error
  below 4.1e-8 rad, with no shared train/validation scene. This verifies
  internal consistency only, not image timing or simulator-frame matching.
- Job 21859940 calibrated 100 MP3D training-scene positions for each of three
  turn-then-forward commands. Median yaw was approximately -10, 0, +10 degrees;
  about 9–10% of translations fell below 0.18 m for a nominal 0.2 m command.
  Missing semantic-annotation warnings do not prevent RGB/navigation use.
- 500-update B1 results show much weaker action-shuffle sensitivity than the
  teammate's reported B1, but evaluation horizon, code and data splits differ.
  Do not claim direct comparability or assert training duration is the cause.
- Longer 3,000-update training from scratch was submitted for XYT and DBIN,
  seeds 3072 and 1: training jobs 21860322, 21860325, 21860329, 21860332;
  matching validation and diagnostics are after-success dependencies, listed
  in `/scratch/xf810/lewm_data/b1_geometry_audit/long_submission_manifest.txt`.
  Same optimizer, split and evaluation as our short runs; training schedule
  changes with budget. Check outcomes and learning curves before conclusions.

