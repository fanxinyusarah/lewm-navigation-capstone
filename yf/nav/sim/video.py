"""Episode videos for the closed-loop runs: egocentric views of several policies next to the goal image, and a
top-down map (navigable area, start, goal, trajectories so far). Written as an animated GIF (PIL only)."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
          (240, 50, 230), (128, 128, 0)]
TILE = (320, 180)


def topdown_from_bridge(r):
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask_png_base64"]))))
    return mask, np.array(r["origin_xz"]), r["mpp"]


def _px(p, origin, mpp):
    return ((p[0] - origin[0]) / mpp, (p[2] - origin[1]) / mpp)  # (col, row)


def _label(img, lines, color=(255, 255, 255)):
    d = ImageDraw.Draw(img)
    for i, s in enumerate(lines):
        d.rectangle([2, 2 + 12 * i, 8 + 6 * len(s), 14 + 12 * i], fill=(0, 0, 0))
        d.text((5, 3 + 12 * i), s, fill=color)
    return img


def write_episode_gif(path, goal_img, runs, topdown, start_pos, goal_pos, title, fps=4):
    """runs: {name: {"frames": [HxWx3], "pos": [[X,Y,Z]], "geo": [m], "stop_dist": [..] or [], "success": bool}}."""
    mask, origin, mpp = topdown
    # crop the map to the region the trajectories use (+1 m margin)
    pts = np.array([p for r in runs.values() for p in r["pos"]] + [start_pos, goal_pos])
    c0, r0 = _px(pts.min(0), origin, mpp)
    c1, r1 = _px(pts.max(0), origin, mpp)
    m = 1.0 / mpp
    box = [int(max(0, c0 - m)), int(max(0, r0 - m)), int(min(mask.shape[1], c1 + m)), int(min(mask.shape[0], r1 + m))]
    base = Image.fromarray(np.where(mask[box[1]:box[3], box[0]:box[2]] > 0, 200, 60).astype(np.uint8)).convert("RGB")
    names = list(runs)
    n_tiles = len(names) + 1
    W = TILE[0] * n_tiles
    scale = min(W / base.width, 360 / base.height)
    mapsz = (max(1, int(base.width * scale)), max(1, int(base.height * scale)))

    def to_map(p):
        c, r = _px(p, origin, mpp)
        return ((c - box[0]) * scale, (r - box[1]) * scale)

    T = max(len(r["frames"]) for r in runs.values())
    goal_tile = _label(Image.fromarray(goal_img).resize(TILE), ["GOAL"])
    out = []
    for t in range(T):
        canvas = Image.new("RGB", (W, TILE[1] + mapsz[1] + 16), (20, 20, 20))
        canvas.paste(goal_tile, (0, 0))
        mp = base.resize(mapsz, Image.NEAREST)
        d = ImageDraw.Draw(mp)
        for i, name in enumerate(names):
            r = runs[name]
            k = min(t, len(r["frames"]) - 1)
            done = t >= len(r["frames"]) - 1
            sd = r["stop_dist"][k] if k < len(r["stop_dist"]) else None
            lines = [f"{name[:40]}", f"step {k}  geo {r['geo'][k]:.2f} m" if r["geo"][k] is not None else f"step {k}"]
            if sd is not None:
                lines.append(f"latent dist {sd:.3f}")
            if done:
                lines.append("REACHED" if r["success"] else "END")
            tile = _label(Image.fromarray(r["frames"][k]).resize(TILE), lines, COLORS[i % len(COLORS)])
            canvas.paste(tile, (TILE[0] * (i + 1), 0))
            xy = [to_map(p) for p in r["pos"][: k + 1]]
            if len(xy) > 1:
                d.line(xy, fill=COLORS[i % len(COLORS)], width=3)
            d.ellipse([xy[-1][0] - 4, xy[-1][1] - 4, xy[-1][0] + 4, xy[-1][1] + 4], fill=COLORS[i % len(COLORS)])
        s, g = to_map(start_pos), to_map(goal_pos)
        d.rectangle([s[0] - 5, s[1] - 5, s[0] + 5, s[1] + 5], outline=(255, 255, 255), width=2)
        d.ellipse([g[0] - 7, g[1] - 7, g[0] + 7, g[1] + 7], outline=(255, 215, 0), width=3)
        canvas.paste(mp, ((W - mapsz[0]) // 2, TILE[1] + 16))
        ImageDraw.Draw(canvas).text((5, TILE[1] + 2), f"{title}   t = {t}   (white square: start, yellow circle: goal)",
                                    fill=(255, 255, 255))
        out.append(canvas)
    out += [out[-1]] * fps  # hold the last frame
    out[0].save(path, save_all=True, append_images=out[1:], duration=int(1000 / fps), loop=0, optimize=True)
