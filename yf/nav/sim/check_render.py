"""Render-vs-real alignment check: does Habitat, placed at a NavDP pose, see what the NavDP camera saw?

For frames of one val scene, the recorded NavDP pose is mapped into Habitat under each of the 8 axis-aligned
ground-plane transforms (nav/sim/sim_geometry.navdp_to_habitat_transforms), rendered with the NavDP camera
(optionally at several pitches), letterboxed exactly like the training images and encoded with the LeWM encoder.
Per (transform, pitch) we report:
  * latent cosine distance render <-> real frame at the same pose (median over frames)
  * the same against a real frame from a random other pose of the scene (the "unrelated" reference)
  * how far the pose had to be snapped to the navmesh (large -> the transform or the origin is wrong)
The best combination should have a render<->real distance well below the unrelated reference; a side-by-side
image grid (real | render) is written for it, to check by eye.

This validates (1) the mesh/world frame, (2) the camera model, and (3) the size of the remaining render gap,
before any planning result is interpreted.

Usage (GPU node, LeWM venv; the bridge is spawned in the habitat env):
    python nav/sim/check_render.py --run <run_dir> --scene ARNzJeq3xxb --glb <path>/ARNzJeq3xxb.glb \
        --raw /scratch/yf2685/lewm-nav/raw --out /scratch/yf2685/lewm-nav/reports/sim/check_render_ARNzJeq3xxb
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent), str(HERE)]

from convert_navdp import iter_trajectories  # noqa: E402
from lewm_sim import DEFAULT_HABITAT_PYTHON, ColorMap, HabitatClient, LeWM, decode_rgb  # noqa: E402
from navdp_geometry import base_poses  # noqa: E402
from sim_geometry import NAVDP_CAMERA, letterbox_array, navdp_pose_to_habitat, navdp_to_habitat_transforms  # noqa: E402


def scene_frames(h5_path, meta_path, scene, n_frames, rng):
    """Pick n_frames (episode-spread) of `scene` from the split file: their row, traj_idx and pose."""
    f = h5py.File(h5_path, "r")
    off, ep_len = f["ep_offset"][:], f["ep_len"][:]
    si, ti = f["scene_idx"][:][off], f["traj_idx"][:][off]
    names = json.load(open(meta_path))["scenes"]
    idx_of = dict(zip(sorted(names), sorted(np.unique(si).tolist())))  # global scene index, same sort order
    eps = np.flatnonzero(si == idx_of[scene])
    rows = []
    for e in rng.permutation(eps):
        for _ in range(2):  # two frames per episode
            k = int(rng.integers(0, ep_len[e]))
            rows.append((int(off[e] + k), int(ti[e]), k))
        if len(rows) >= n_frames:
            break
    rows = rows[:n_frames]
    pix = np.stack([f["pixels"][r] for r, _, _ in rows])
    pose = np.stack([f["pose"][r] for r, _, _ in rows]).astype(float)
    return rows, pix, pose


def camera_heights(raw_dir, scene, rows):
    """World z of the base (= camera position, see navdp_geometry) for the chosen frames, from the raw data."""
    need = {}
    for _, t, k in rows:
        need.setdefault(t, []).append(k)
    z = {}
    for t_idx, (traj, df, _) in enumerate(iter_trajectories(raw_dir, scene)):
        if t_idx in need:
            cam = np.array([np.stack(x) for x in df["action"]], dtype=np.float64).reshape(-1, 4, 4)
            ext = np.vstack(np.array(df["observation.camera_extrinsic"].tolist()[0])).reshape(4, 4)
            P = base_poses(cam, ext)
            for k in need[t_idx]:
                z[(t_idx, k)] = float(P[k, 2, 3])
        if len(z) == sum(len(v) for v in need.values()):
            break
    return np.array([z[(t, k)] for _, t, k in rows])


def gray_small(pix):
    """Letterboxed RGB uint8 (N, 224, 224, 3) -> grayscale 18x32 of the image area (padding cropped)."""
    nh = round(224 * NAVDP_CAMERA["height"] / NAVDP_CAMERA["width"])
    top = (224 - nh) // 2
    t = torch.from_numpy(np.asarray(pix, np.float32)[:, top: top + nh].mean(-1))[:, None]
    return F.adaptive_avg_pool2d(t, (18, 32)).flatten(1).numpy()


def corr(a, b):
    """Row-wise Pearson correlation."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-9)


def compare(lewm, imgs, z_real, real_pix, g_real, other):
    """Render vs. real at the same pose, against a real frame of another pose: latent cosine and pixels."""
    z_ren = lewm.encode(imgs)
    d_same = 1 - F.cosine_similarity(z_ren, z_real, dim=-1)
    d_other = 1 - F.cosine_similarity(z_ren, z_real[other], dim=-1)
    boxed = np.stack([letterbox_array(im) for im in imgs])
    g_ren = gray_small(boxed)
    c_same, c_other = corr(g_ren, g_real), corr(g_ren, g_real[other])
    # real <-> real of another pose: the latent "unrelated" level without any render gap
    d_rr = 1 - F.cosine_similarity(z_real, z_real[other], dim=-1)
    return {"cos_same_median": float(d_same.median()), "cos_unrelated_median": float(d_other.median()),
            "cos_real_vs_real_unrelated_median": float(d_rr.median()),
            "frac_same_closer": float((d_same < d_other).float().mean()),
            "pix_corr_same_median": float(np.median(c_same)), "pix_corr_unrelated_median": float(np.median(c_other)),
            "frac_pix_same_higher": float((c_same > c_other).mean()),
            "brightness_ratio": float(boxed[boxed.sum(-1) > 0].mean() / real_pix[real_pix.sum(-1) > 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="LeWM run dir (encoder used for the latent comparison)")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--navmesh", default=None)
    ap.add_argument("--raw", default="/scratch/yf2685/lewm-nav/raw/matterport3d_d435i")
    ap.add_argument("--h5", default="/scratch/yf2685/lewm-nav/h5/val.h5")
    ap.add_argument("--pitch-deg", type=float, nargs="+", default=[NAVDP_CAMERA["pitch_deg"], 0.0])
    ap.add_argument("--hfov-deg", type=float, nargs="+", default=[NAVDP_CAMERA["hfov_deg"]])
    ap.add_argument("--light", nargs="+", default=["none"], choices=["none", "default"])
    ap.add_argument("--transforms", nargs="+", default=None, help="subset of transform names (default: all 8)")
    ap.add_argument("--color", default=None, help="ColorMap json to apply to renders (from --fit-color)")
    ap.add_argument("--fit-color", default=None, help="fit a ColorMap on this scene's aligned pairs, save here")
    ap.add_argument("--n-frames", type=int, default=40)
    ap.add_argument("--habitat-python", default=DEFAULT_HABITAT_PYTHON)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows, real_pix, pose = scene_frames(args.h5, Path(args.h5).with_name(Path(args.h5).stem + "_meta.json"),
                                        args.scene, args.n_frames, rng)
    z_base = camera_heights(args.raw, args.scene, rows)
    lewm = LeWM(args.run)
    z_real = lewm.encode(list(real_pix))
    other = rng.permutation(len(rows))  # unrelated reference: real frame of another pose
    other = np.where(other == np.arange(len(rows)), (other + 1) % len(rows), other)
    g_real = gray_small(real_pix)
    transforms = [(n, M) for n, M in navdp_to_habitat_transforms() if args.transforms is None or n in args.transforms]

    color = ColorMap.load(args.color) if args.color else None
    results = []
    for light, hfov, pitch in itertools.product(args.light, args.hfov_deg, args.pitch_deg):
        bridge = ["--pitch-deg", pitch, "--hfov-deg", hfov, "--light", light]
        with HabitatClient(args.glb, args.navmesh, args.habitat_python, bridge) as sim:
            for name, M in transforms:
                imgs, snaps = [], []
                for p, zb in zip(pose, z_base):
                    (X, Z), h = navdp_pose_to_habitat(p, M)
                    # Habitat Y = world up; the agent stands on the floor below the camera
                    Y = zb - NAVDP_CAMERA["height_m"]
                    # render at the recorded pose itself; only report how far it is from the navmesh
                    r = sim("set_pose", position=[float(X), float(Y), float(Z)], heading=float(h), snap=False)
                    imgs.append(decode_rgb(r))
                    snaps.append(np.nan if r["snap_dist_ground_m"] is None else r["snap_dist_ground_m"])
                base = {"transform": name, "det": float(np.linalg.det(M)), "pitch_deg": pitch, "hfov_deg": hfov,
                        "light": light, "frac_no_navmesh": float(np.isnan(snaps).mean()),
                        "snap_m_median": float(np.nanmedian(snaps)) if np.isfinite(snaps).any() else None,
                        "snap_m_p90": float(np.nanquantile(snaps, 0.9)) if np.isfinite(snaps).any() else None}
                variants = {"raw": imgs}
                if args.fit_color:
                    nh = round(224 * NAVDP_CAMERA["height"] / NAVDP_CAMERA["width"])
                    cmap = ColorMap.fit(np.stack([letterbox_array(im) for im in imgs]), real_pix,
                                        pad_rows=slice((224 - nh) // 2, (224 - nh) // 2 + nh))
                    cmap.save(args.fit_color, scene=args.scene, config=base)
                    variants["color_fitted_in_sample"] = [cmap(im) for im in imgs]
                if color is not None:
                    variants["color"] = [color(im) for im in imgs]
                for vname, vimgs in variants.items():
                    res = {**base, "variant": vname, **compare(lewm, vimgs, z_real, real_pix, g_real, other)}
                    results.append(res)
                    print(json.dumps(res), flush=True)
                    key = f"{name}_{light}_hfov{hfov:.0f}_pitch{pitch:.0f}_{vname}"
                    boxed = np.stack([letterbox_array(im) for im in vimgs[:6]])
                    tiles = [np.concatenate([real_pix[i], boxed[i]], 1) for i in range(len(boxed))]
                    Image.fromarray(np.concatenate(tiles, 0)).save(out / f"grid_{key}.png")

    best = max(results, key=lambda r: r["pix_corr_same_median"])
    summary = {"scene": args.scene, "glb": args.glb, "run": args.run, "n_frames": len(rows), "best": best,
               "all": sorted(results, key=lambda r: -r["pix_corr_same_median"]),
               "note": "valid transforms have det = -1; same-pose should beat the unrelated reference (pixels and latent)"}
    json.dump(summary, open(out / "check_render.json", "w"), indent=2)
    print("BEST", json.dumps(best))
    print("saved", out)


if __name__ == "__main__":
    main()
