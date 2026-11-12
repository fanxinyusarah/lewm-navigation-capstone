"""Model side of the simulator experiments: Habitat bridge client + a frozen LeWM that encodes frames and scores
candidate action sequences against a goal image. Runs in the LeWM venv; the bridge runs in a habitat env.

Action handling reuses nav/eval_goal.ActionEncoder (raw [dx, dy, dtheta] -> representation -> train z-score),
which Stage 7 verified to reproduce the dataset's model input exactly. Images go through the same letterbox as
nav/convert_navdp.py and the same preprocessor as training.
"""

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "nav"), str(HERE)]

from eval_goal import ActionEncoder  # noqa: E402
from sim_geometry import letterbox_array  # noqa: E402
from train_nav import build_datasets  # noqa: E402
from utils import get_img_preprocessor  # noqa: E402

DEFAULT_HABITAT_PYTHON = os.environ.get("HABITAT_PYTHON", "/scratch/xf810/envs/memnav-habitat-py39/bin/python")
PREFIX = "LEWM_BRIDGE:"


class HabitatClient:
    def __init__(self, glb, navmesh=None, python=DEFAULT_HABITAT_PYTHON, extra_args=(), log=None):
        cmd = [python, "-u", str(HERE / "habitat_bridge.py"), "--glb", str(glb), *map(str, extra_args)]
        if navmesh:
            cmd += ["--navmesh", str(navmesh)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                     stderr=log)
        self.info = self._receive()
        if not self.info.get("ready"):
            raise RuntimeError(f"bridge not ready: {self.info}")

    def _receive(self):
        for line in self.proc.stdout:
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])
        raise RuntimeError(f"habitat bridge exited with code {self.proc.poll()}")

    def __call__(self, op, **kw):
        self.proc.stdin.write(json.dumps({"op": op, **kw}) + "\n")
        self.proc.stdin.flush()
        r = self._receive()
        if not r.get("ok"):
            raise RuntimeError(f"bridge error on {op}: {r.get('error')}")
        return r

    def close(self):
        if self.proc.poll() is None:
            try:
                self("close")
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def decode_rgb(obs, color=None):
    """Bridge observation -> (H, W, 3) uint8 as rendered (480 x 270); `color`: optional ColorMap."""
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["rgb_png_base64"]))).convert("RGB"))
    return color(img) if color is not None else img


class ColorMap:
    """Render -> NavDP colour calibration: mesh holes (pure black in Habitat) are filled with the NavDP background
    grey, then a monotone per-channel lookup table maps Habitat colours to NavDP colours.
    Fitted on pixel-aligned render/real pairs of a train scene (check_render.py --fit-color)."""

    def __init__(self, lut, hole_rgb=(70, 70, 70), hole_max=3):
        self.lut = np.asarray(lut, dtype=np.uint8)  # (3, 256)
        self.hole_rgb, self.hole_max = np.asarray(hole_rgb, np.uint8), hole_max

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["lut"], d["hole_rgb"], d.get("hole_max", 3))

    @staticmethod
    def is_hole(img, hole_max=3):
        return (np.asarray(img)[..., :3] <= hole_max).all(-1)

    @classmethod
    def fit(cls, renders, reals, hole_rgb=(70, 70, 70), hole_max=3, pad_rows=None):
        """renders, reals: aligned (N, H, W, 3) uint8. Per channel and render value, the median real value
        (made monotone, gaps interpolated)."""
        renders, reals = np.asarray(renders), np.asarray(reals)
        if pad_rows is not None:
            renders, reals = renders[:, pad_rows], reals[:, pad_rows]
        keep = ~cls.is_hole(renders, hole_max)
        lut = np.zeros((3, 256))
        for c in range(3):
            x, y = renders[..., c][keep].astype(int), reals[..., c][keep].astype(float)
            med = np.full(256, np.nan)
            for v in np.unique(x):
                sel = y[x == v]
                if len(sel) >= 20:
                    med[v] = np.median(sel)
            ok = np.flatnonzero(np.isfinite(med))
            curve = np.interp(np.arange(256), ok, med[ok])
            lut[c] = np.maximum.accumulate(curve)
        return cls(np.clip(np.round(lut), 0, 255), hole_rgb, hole_max)

    def save(self, path, **extra):
        json.dump({"lut": self.lut.tolist(), "hole_rgb": self.hole_rgb.tolist(), "hole_max": self.hole_max, **extra},
                  open(path, "w"))

    def __call__(self, img):
        img = np.asarray(img)[..., :3]
        out = np.stack([self.lut[c][img[..., c]] for c in range(3)], -1)
        out[self.is_hole(img, self.hole_max)] = self.hole_rgb
        return out


class LeWM:
    """Frozen LeWM run: encode frames, roll out candidate action sequences, score them against a goal."""

    def __init__(self, run_dir, weights=None):
        run = Path(run_dir)
        cfg = OmegaConf.load(run / "config.yaml")
        if cfg.nav.action_rep == "concat":
            raise ValueError("concat actions are not supported")
        cfg.num_preds = 1
        train_ds, val_ds = build_datasets(cfg)
        self.cfg, self.H = cfg, cfg.history_size
        self.act_enc = ActionEncoder(train_ds, val_ds)
        self.img_tf = get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)
        wpath = Path(weights) if weights else max((run / "weights").glob("weights_epoch_*.pt"),
                                                  key=lambda p: int(p.stem.split("_")[-1]))
        self.weights = wpath.name
        model = hydra.utils.instantiate(cfg.model)
        model.load_state_dict(torch.load(wpath, map_location="cpu"))
        self.model = model.cuda().eval()

    @torch.no_grad()
    def encode(self, frames):
        """List of (224, 224, 3) letterboxed uint8 frames (or raw renders, letterboxed here) -> (T, D)."""
        arr = np.stack([f if f.shape[:2] == (224, 224) else letterbox_array(f) for f in frames])
        px = self.img_tf({"pixels": torch.from_numpy(arr).permute(0, 3, 1, 2)})["pixels"].unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.encode({"pixels": px})["emb"][0].float()

    @torch.no_grad()
    def rollout(self, hist_z, hist_raw, cand_raw):
        """hist_z (H, D) latents of the last H frames; hist_raw (H-1, 3) raw actions leading into them;
        cand_raw (C, K, 3) raw candidate actions out of the last frame -> (C, K, D) predicted latents."""
        C, K, _ = cand_raw.shape
        H = self.H
        seq_raw = torch.cat([torch.as_tensor(hist_raw, dtype=torch.float32)[None].expand(C, H - 1, 3),
                             torch.as_tensor(cand_raw, dtype=torch.float32)], 1)
        act = self.act_enc(seq_raw).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act_emb = self.model.action_encoder(act).float()
            z = hist_z[None].expand(C, H, hist_z.shape[-1]).clone()
            preds = []
            for k in range(K):
                p = self.model.predict(z[:, -H:], act_emb[:, k: k + H])[:, -1:].float()
                preds.append(p)
                z = torch.cat([z, p], 1)
        return torch.cat(preds, 1)

    @staticmethod
    def distance(pred, goal_z, metric="cos"):
        """pred (..., D), goal (D,) -> (...) latent distance (lower = closer to the goal)."""
        if metric == "mse":
            return (pred - goal_z).pow(2).mean(-1)
        return 1 - F.cosine_similarity(pred, goal_z.expand_as(pred), dim=-1)
