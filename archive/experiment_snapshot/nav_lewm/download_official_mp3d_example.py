"""Download official MP3D example assets for availability/split audit only.

Do not use the scene for model selection or simulator evaluation before
checking the output against the project's held-out scene split.
"""
import json
import os
import urllib.request
import zipfile
from pathlib import Path

root = Path('/scratch/xf810/lewm_data/mp3d_official_example')
split_path = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json')
url = 'https://dl.fbaipublicfiles.com/habitat/mp3d/mp3d_example_v1.1.zip'
root.mkdir(parents=True, exist_ok=True)
archive = root / 'mp3d_example_v1.1.zip'
partial = root / 'download.partial'
manifest = root / 'availability.json'
if manifest.exists() or archive.exists() or partial.exists():
    raise FileExistsError('existing output: inspect before retry')
request = urllib.request.Request(url, headers={'User-Agent': 'NYUSH-capstone-research/1.0'})
with urllib.request.urlopen(request, timeout=60) as response, partial.open('xb') as out:
    while True:
        buf = response.read(1024 * 1024)
        if not buf:
            break
        out.write(buf)
os.replace(partial, archive)
split = json.loads(split_path.read_text())
with zipfile.ZipFile(archive) as z:
    bad = z.testzip()
    if bad:
        raise ValueError(f'archive integrity failed: {bad}')
    names = z.namelist()
    scenes = {group: [scene for scene in split[group] if any(scene in name for name in names)]
              for group in ('train', 'val', 'test')}
    assets = [name for name in names if name.lower().endswith(('.glb', '.navmesh', '.json'))]
result = {'source': url, 'archive': str(archive), 'archive_bytes': archive.stat().st_size,
          'assets': assets, 'scene_ids_matched_by_filename': scenes,
          'note': 'Filename-only split audit. No scene extracted or opened; no model selection or evaluation.'}
manifest.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
