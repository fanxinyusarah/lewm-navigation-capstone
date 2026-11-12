"""Convert an extracted MP3D (Scene-N1) matterport_mesh OBJ into a GLB that habitat-sim can load.

Same method as the teammate's provisional conversion (trimesh, no rotation, process=False): habitat-sim loads it
upright, and check_render.py finds the NavDP -> Habitat ground transform empirically.

Usage (LeWM venv with trimesh):
    python nav/sim/convert_scene.py --scene-dir /scratch/yf2685/lewm-nav/scenes/mp3d_n1/ARNzJeq3xxb \
        --out /scratch/yf2685/lewm-nav/scenes/glb/ARNzJeq3xxb.glb
"""

import argparse
import json
from pathlib import Path

import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    objs = sorted(Path(args.scene_dir).rglob("matterport_mesh/*/*.obj"))
    if len(objs) != 1:
        raise ValueError(f"expected one matterport_mesh OBJ under {args.scene_dir}, found {objs}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(str(objs[0]), force="scene", process=False)
    scene.export(str(out))
    check = trimesh.load(str(out), force="scene", process=False)
    if not check.geometry:
        raise ValueError("empty scene after export")
    audit = {"source": str(objs[0]), "output": str(out), "bytes": out.stat().st_size,
             "geometries": len(check.geometry), "source_bounds": scene.bounds.tolist(),
             "output_bounds": check.bounds.tolist()}
    out.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
