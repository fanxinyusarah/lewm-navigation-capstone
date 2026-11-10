"""Stage 7 (offline, no simulator): is "latent distance to the goal image" a usable planning cost?

Part A -- latent distance vs. geometry (whole episodes, encoder only).
  Every `frameskip`-th frame of an episode is encoded. For each goal frame g and each other frame i of the same
  episode with |i - g| <= --max-gap observations, we compare the latent distance d(z_i, z_g) (MSE and cosine)
  with the true planar distance ||p_i - p_g|| and heading difference |yaw_i - yaw_g| (from the `pose` column).
  Reported:
    * within-goal Spearman rho (latent vs. planar distance), averaged over goals -- the planner ranks states
      against ONE goal, so this is the number that matters; also vs. heading difference
    * pooled Spearman over all pairs
    * mean latent distance per planar-distance bin, and for random cross-episode pairs (the "far" level)

Part B -- multi-step candidate ranking against a goal image.
  Clips of H + K observations; the goal is the true embedding of observation H-1+k (k = 1..K). Each clip gets
  candidate action sequences of K steps that are rolled out with the predictor and scored by d(z_hat_k, z_goal):
    * c = 0: the recorded future actions (the truth)
    * in-batch negatives: recorded futures of other clips (--n-batch-neg)
    * structured negatives: straight ahead, constant arcs dtheta in {+-0.1, +-0.2, +-0.35} rad per step at the
      mean step length (inside the training distribution), and the truth mirrored left/right
  Reported per k (tie-aware: candidates whose model input equals the truth's are not counted as beating it,
  which matters for disc / dbin): top-1 / mean rank of the truth (all candidates, and against structured negatives only), and
  a geometric check over the non-true candidates: Spearman rho between the model score and the endpoint error
  ||p_c(k) - p_true(k)|| of the commanded poses, and the endpoint error of the model's pick vs. random / best.
  Caveat: the outcome of a non-recorded candidate is only known as its commanded pose (no images, no
  collisions), so the geometric check tests ranking in pose space, not in the real environment.

Usage:
    python nav/eval_goal.py --run <run_dir> [--split val] [--weights ...] [--max-k 8] [--max-clips 4000]
"""

import argparse
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "nav")]

from navdp_geometry import to_representation, wrap_angle  # noqa: E402
from train_nav import build_datasets  # noqa: E402  (also registers the `eval` resolver)
from utils import get_img_preprocessor  # noqa: E402

ARC_DTHETA = (0.1, -0.1, 0.2, -0.2, 0.35, -0.35)  # rad per step; fs8 train std of dtheta is 0.16
DIST_BINS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)  # metres


def spearman(x, y):
    """Spearman rho along the last dim (no tie correction; inputs are continuous). NaN if < 3 points."""
    if x.shape[-1] < 3:
        return torch.full(x.shape[:-1], float("nan"), dtype=torch.float64)
    rx = x.double().argsort(-1).argsort(-1).double()
    ry = y.double().argsort(-1).argsort(-1).double()
    rx, ry = rx - rx.mean(-1, keepdim=True), ry - ry.mean(-1, keepdim=True)
    return (rx * ry).sum(-1) / (rx.pow(2).sum(-1).sqrt() * ry.pow(2).sum(-1).sqrt()).clamp_min(1e-12)


def latent_dist(a, b):
    return {"mse": (a - b).pow(2).mean(-1), "cos": 1 - F.cosine_similarity(a, b, dim=-1)}


def compose_t(actions):
    """(..., K, 3) local [dx, dy, dtheta] steps -> (..., K, 3) poses after each step, starting at the origin."""
    x = torch.zeros(actions.shape[:-2], dtype=actions.dtype, device=actions.device)
    y, yaw, out = x.clone(), x.clone(), []
    for k in range(actions.shape[-2]):
        dx, dy, dth = actions[..., k, 0], actions[..., k, 1], actions[..., k, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        x, y = x + c * dx - s * dy, y + s * dx + c * dy
        yaw = torch.remainder(yaw + dth + np.pi, 2 * np.pi) - np.pi
        out.append(torch.stack([x, y, yaw], -1))
    return torch.stack(out, -2)


class ActionEncoder:
    """Raw [dx, dy, dtheta] -> model action input, exactly as the dataset + normaliser of build_datasets."""

    def __init__(self, train_ds, val_ds):
        self.ds = val_ds
        self.mean = self.std = None
        if val_ds.action_rep not in ("disc", "dbin"):
            a = torch.from_numpy(np.asarray(train_ds.get_col_data("action"), dtype=np.float32))
            a = a[~torch.isnan(a).any(1)]
            self.mean, self.std = a.mean(0), a.std(0).clamp_min(1e-6)

    def __call__(self, raw):
        a = torch.from_numpy(self.ds._convert(raw.reshape(-1, 3).cpu().numpy())).reshape(*raw.shape[:-1], -1)
        if self.mean is not None:
            a = (a - self.mean) / self.std
        return torch.nan_to_num(a, 0.0).to(raw.device)


@torch.no_grad()
def encode_frames(model, pixels, chunk=64):
    """(T, C, H, W) preprocessed frames -> (T, D) embeddings; the encoder is per-frame."""
    out = []
    for s in range(0, len(pixels), chunk):
        p = pixels[s: s + chunk].unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.encode({"pixels": p})["emb"][0].float())
    return torch.cat(out)


@torch.no_grad()
def part_a(model, ds, img_tf, args, rng):
    """Latent vs. geometric distance within episodes."""
    ds._open()
    ep_len = np.asarray(ds.h5_file["ep_len"][:])
    fs, J = ds.frameskip, args.max_gap
    eps = [e for e in rng.permutation(len(ep_len)) if ep_len[e] >= fs * 4][: args.max_episodes]
    keep_keys, keep_tf = ds._keys, ds.transform
    ds._keys, ds.transform = ["pixels"], None  # images only (poses are read directly); no action normaliser
    within = {m: {"dist": [], "yaw": []} for m in ("mse", "cos")}
    pooled = {"mse": [], "cos": [], "dist": [], "yaw": []}
    embs = []
    try:
        for e in eps:
            n_obs = (int(ep_len[e]) - 1) // fs + 1
            frames = ds._load_slice(int(e), 0, (n_obs - 1) * fs + 1)
            frames = img_tf(frames)
            z = encode_frames(model, frames["pixels"])
            g0 = int(ds.offsets[e])
            pose = torch.from_numpy(np.asarray(ds.h5_file["pose"][g0: g0 + (n_obs - 1) * fs + 1: fs], dtype=np.float64))
            n = min(len(z), len(pose))
            z, pose = z[:n].cpu(), pose[:n]
            embs.append(z)
            ii, gg = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            mask = (ii != gg) & ((ii - gg).abs() <= J)
            d_lat = latent_dist(z[:, None], z[None])  # (n, n)
            d_xy = (pose[:, None, :2] - pose[None, :, :2]).norm(dim=-1)
            d_yaw = torch.from_numpy(np.abs(wrap_angle((pose[:, None, 2] - pose[None, :, 2]).numpy())))
            for m, d in d_lat.items():
                pooled[m].append(d[mask])
            pooled["dist"].append(d_xy[mask])
            pooled["yaw"].append(d_yaw[mask])
            for g in range(n):  # within-goal ranking: frames i near goal g
                sel = mask[:, g]
                if sel.sum() < 4:
                    continue
                for m, d in d_lat.items():
                    within[m]["dist"].append(float(spearman(d[sel, g], d_xy[sel, g])))
                    within[m]["yaw"].append(float(spearman(d[sel, g], d_yaw[sel, g])))
    finally:
        ds._keys, ds.transform = keep_keys, keep_tf

    pooled = {k: torch.cat(v).double() for k, v in pooled.items()}
    # cross-episode reference: random frame pairs from different episodes
    lens = torch.tensor([len(z) for z in embs])
    flat, ep_id = torch.cat(embs), torch.repeat_interleave(torch.arange(len(embs)), lens)
    a, b = torch.randint(len(flat), (20000,)), torch.randint(len(flat), (20000,))
    a, b = a[ep_id[a] != ep_id[b]], b[ep_id[a] != ep_id[b]]
    cross = {m: float(d.mean()) for m, d in latent_dist(flat[a], flat[b]).items()}

    bins = []
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        s = (pooled["dist"] >= lo) & (pooled["dist"] < hi)
        bins.append({"bin_m": [lo, hi], "n": int(s.sum()),
                     **{f"{m}_mean": float(pooled[m][s].mean()) if s.any() else None for m in ("mse", "cos")},
                     **{f"{m}_std": float(pooled[m][s].std()) if s.sum() > 1 else None for m in ("mse", "cos")}})
    return {
        "n_episodes": len(embs), "n_pairs": int(len(pooled["dist"])), "max_gap_obs": J,
        "within_goal_spearman": {m: {k: float(np.nanmean(v)) for k, v in d.items()} for m, d in within.items()},
        "within_goal_n": len(within["mse"]["dist"]),
        "pooled_spearman": {m: {"dist": float(spearman(pooled[m], pooled["dist"])),
                                "yaw": float(spearman(pooled[m], pooled["yaw"]))} for m in ("mse", "cos")},
        "latent_by_distance_bin": bins,
        "cross_episode_mean": cross,
    }


def structured_candidates(true_raw, step_m):
    """(B, K, 3) true raw futures -> (B, S, K, 3): straight, constant arcs, mirrored truth."""
    B, K, _ = true_raw.shape
    cands = []
    for dth in (0.0, *ARC_DTHETA):  # chord of an arc of length step_m turning by dth: endpoint of smooth turning
        step = torch.tensor([step_m * np.cos(dth / 2), step_m * np.sin(dth / 2), dth], dtype=true_raw.dtype)
        cands.append(step.expand(B, K, 3))
    cands.append(true_raw * torch.tensor([1.0, -1.0, -1.0], dtype=true_raw.dtype))  # mirror left/right
    return torch.stack(cands, 1).to(true_raw.device)


@torch.no_grad()
def part_b(model, ds, act_enc, H, args, rng):
    """Multi-step ranking of candidate action sequences against the goal image."""
    K, fs = args.max_k, ds.frameskip
    idx = rng.permutation(len(ds))[: args.max_clips].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch_size,
                                         num_workers=8, shuffle=False, drop_last=True)
    raw_src = ds._cache[ds.src_col]
    step_m = float(np.nanmean(raw_src[:, 0]))
    struct_names = ["straight"] + [f"arc{d:+.2f}" for d in ARC_DTHETA] + ["mirror"]
    S, NB = len(struct_names), args.n_batch_neg
    acc = {m: {k: [] for k in ("rank_all", "rank_struct", "geo_rho", "err_pick", "err_rand", "err_best",
                               "pick_struct", "valid_all", "valid_struct", "chance")} for m in ("mse", "cos")}
    pos, reenc_err, n_differ = 0, 0.0, []
    tie_gen = torch.Generator().manual_seed(args.seed)
    for batch in loader:
        B = batch["pixels"].shape[0]
        clip_ids = idx[pos: pos + B]
        pos += B
        starts = np.array([ds.offsets[ds.clip_indices[i][0]] + ds.clip_indices[i][1] for i in clip_ids])
        true_raw = torch.from_numpy(np.stack([raw_src[s + (H - 1 + np.arange(K)) * fs] for s in starts])).double()
        if torch.isnan(true_raw).any():  # incomplete future (end of episode) -> drop those clips
            ok = ~torch.isnan(true_raw).any((1, 2))
        else:
            ok = torch.ones(B, dtype=torch.bool)

        pixels = batch["pixels"].cuda()
        action = torch.nan_to_num(batch["action"], 0.0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode({"pixels": pixels, "action": action})
        emb = out["emb"].float()
        ctx, goals = emb[:, :H], emb[:, H: H + K]  # goal for horizon k = emb[:, H-1+k]

        # candidates: (B, C, K, 3) raw; c=0 truth, then in-batch negatives, then structured
        neg = torch.stack([true_raw.roll(j, 0) for j in range(1, NB + 1)], 1)
        cand_raw = torch.cat([true_raw[:, None], neg, structured_candidates(true_raw, step_m)], 1)
        C = cand_raw.shape[1]
        hist = action[:, : H - 1]  # recorded actions leading into the context observations
        cand_in = act_enc(cand_raw.float()).cuda()  # (B, C, K, A)
        # guard: the re-encoded truth must equal the dataset's own action input for those steps
        reenc_err = max(reenc_err, float((cand_in[ok.cuda(), 0] - action[ok.cuda(), H - 1: H - 1 + K]).abs().max()))
        seq = torch.cat([hist[:, None].expand(B, C, *hist.shape[1:]), cand_in], 2).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act_emb = model.action_encoder(seq).float()
            z = ctx[:, None].expand(B, C, *ctx.shape[1:]).flatten(0, 1)
            preds = []
            for k in range(K):
                p = model.predict(z[:, -H:], act_emb[:, k: k + H])[:, -1:].float()
                preds.append(p)
                z = torch.cat([z, p], 1)
        preds = torch.cat(preds, 1).view(B, C, K, -1)

        # (B, C-1, K): candidate's model input differs from the truth's in some step <= k (discrete reps tie a lot)
        differs = (cand_in[:, 1:] != cand_in[:, :1]).any(-1).cummax(-1).values.cpu()
        n_differ.append(differs.double().mean((0, 1)))
        end = compose_t(cand_raw)  # (B, C, K, 3) commanded poses
        err = (end[..., :2] - end[:, :1, :, :2]).norm(dim=-1)  # endpoint error vs. truth, (B, C, K)
        for m, score in latent_dist(preds, goals[:, None]).items():  # (B, C, K)
            score, ok_ = score.double().cpu(), ok
            beats = (score[:, 1:] < score[:, :1]) & differs  # tie-aware: identical inputs cannot beat the truth
            r_all = beats.sum(1)  # (B, K) candidates beating the truth
            r_str = beats[:, NB:].sum(1)
            alt_s, alt_e = score[:, 1:].transpose(1, 2), err[:, 1:].transpose(1, 2).cpu()  # (B, K, C-1)
            # random tie-break among identical scores (discrete reps), so ties do not favour any candidate type
            pick = (alt_s + 1e-9 * alt_s.abs().amax((1, 2), keepdim=True) * torch.rand(alt_s.shape, generator=tie_gen)
                    ).argmin(-1, keepdim=True)
            a = acc[m]
            a["rank_all"].append(r_all[ok_])
            a["rank_struct"].append(r_str[ok_])
            a["valid_all"].append(differs.any(1)[ok_].double())  # (B, K): at least one differing candidate
            a["valid_struct"].append(differs[:, NB:].any(1)[ok_].double())
            a["chance"].append(1 / (1 + differs.sum(1)[ok_].double()))
            a["geo_rho"].append(spearman(alt_s, alt_e)[ok_])
            a["err_pick"].append(alt_e.gather(-1, pick)[..., 0][ok_])
            a["err_rand"].append(alt_e.mean(-1)[ok_])
            a["err_best"].append(alt_e.min(-1).values[ok_])
            a["pick_struct"].append((pick[..., 0] >= NB)[ok_].double())

    res = {"n_clips": None, "n_candidates": C, "n_batch_neg": NB, "structured": struct_names,
           "step_m": step_m, "chance_top1": 1 / C, "truth_reencode_max_abs_err": reenc_err,
           "frac_candidates_differing_from_truth": torch.stack(n_differ).mean(0).tolist(), "by_metric": {}}
    if reenc_err > 1e-3:
        print(f"WARNING: re-encoded true actions differ from the dataset input (max abs err {reenc_err:.3g})")
    for m, a in acc.items():
        a = {k: torch.cat(v).double() for k, v in a.items()}
        res["n_clips"] = len(a["rank_all"])
        res["by_metric"][m] = {
            # over clips with >= 1 candidate whose input differs from the truth; chance = mean 1/(1 + #differing)
            "top1": (((a["rank_all"] == 0) * a["valid_all"]).sum(0) / a["valid_all"].sum(0)).tolist(),
            "chance_top1": ((a["chance"] * a["valid_all"]).sum(0) / a["valid_all"].sum(0)).tolist(),
            "mean_rank": ((a["rank_all"] * a["valid_all"]).sum(0) / a["valid_all"].sum(0)).tolist(),
            "top1_vs_structured": (((a["rank_struct"] == 0) * a["valid_struct"]).sum(0)
                                   / a["valid_struct"].sum(0)).tolist(),
            "frac_clips_valid": a["valid_all"].mean(0).tolist(),
            "geo_spearman": a["geo_rho"].nanmean(0).tolist(),
            "endpoint_err_pick_m": a["err_pick"].mean(0).tolist(),
            "endpoint_err_random_m": a["err_rand"].mean(0).tolist(),
            "endpoint_err_best_m": a["err_best"].mean(0).tolist(),
            "pick_is_structured": a["pick_struct"].mean(0).tolist(),
        }
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--weights", default=None, help="default: last weights_epoch_*.pt")
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--max-clips", type=int, default=4000)
    ap.add_argument("--n-batch-neg", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--max-gap", type=int, default=16, help="part A: max |i - g| in observations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", choices=["a", "b"], default=None)
    ap.add_argument("--out", default=None, help="default: <run>/eval_goal_<split>.json")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = OmegaConf.load(run / "config.yaml")
    if cfg.nav.action_rep == "concat":
        raise SystemExit("concat actions are not supported (candidates are built per block step)")
    cfg.num_preds = args.max_k
    cfg.nav.val_file = f"{args.split}.h5"
    cfg.nav.max_val_episodes = None
    train_ds, ds = build_datasets(cfg)
    if args.n_batch_neg >= args.batch_size:
        raise SystemExit("--n-batch-neg must be < --batch-size")

    wpath = Path(args.weights) if args.weights else max(
        (run / "weights").glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model = model.cuda().eval()

    result = {"run": str(run), "weights": wpath.name, "split": args.split, "action_rep": ds.action_rep,
              "frameskip": ds.frameskip, "inv_weight": float(OmegaConf.select(cfg, "loss.inv.weight", default=0.0)),
              "args": vars(args)}
    if args.skip != "a":
        img_tf = get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)
        result["latent_vs_geometry"] = part_a(model, ds, img_tf, args, np.random.default_rng(args.seed))
    if args.skip != "b":
        result["goal_ranking"] = part_b(model, ds, ActionEncoder(train_ds, ds), cfg.history_size, args,
                                        np.random.default_rng(args.seed))

    out = Path(args.out) if args.out else run / f"eval_goal_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, "w"), indent=2)
    if "latent_vs_geometry" in result:
        r = result["latent_vs_geometry"]
        print("within-goal spearman:", json.dumps(r["within_goal_spearman"]), "cross-episode:", r["cross_episode_mean"])
    if "goal_ranking" in result:
        for m, r in result["goal_ranking"]["by_metric"].items():
            print(f"[{m}] top1@k:", " ".join(f"{v:.3f}" for v in r["top1"]),
                  "| geo rho@k:", " ".join(f"{v:.2f}" for v in r["geo_spearman"]))
    print("saved", out)


if __name__ == "__main__":
    main()
