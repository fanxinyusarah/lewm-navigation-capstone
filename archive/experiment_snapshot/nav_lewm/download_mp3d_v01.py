"""Fetch the v0.1-full MP3D D435i archives into an independent directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from huggingface_hub import hf_hub_download

SOURCE = Path('/scratch/xf810/data/InternData-N1-v0.1-apartment1')
DEST = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01full_d435i')
PREFIX = 'vln_n1/traj_data/matterport3d_d435i'
REV = 'c331fef87e8a4d1a0dfd6dddd83f0417610f0768'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = SOURCE / PREFIX
    files = sorted(src.glob('*.tar.gz'))
    if len(files) != 68:
        raise RuntimeError(f'Expected 68 scene archives, found {len(files)}')
    entries = []
    for p in files:
        rel = f'{PREFIX}/{p.name}'
        pointer = subprocess.check_output(['git', '-C', str(SOURCE), 'show', f'{REV}:{rel}'], text=True)
        fields = dict(line.split(' ', 1) for line in pointer.strip().splitlines())
        sha = fields['oid'].removeprefix('sha256:')
        size = int(fields['size'])
        entries.append({'file': rel, 'sha256': sha, 'size': size})
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'manifest.json').write_text(json.dumps({'repo': 'InternRobotics/InternData-N1', 'revision': REV, 'camera': 'd435i', 'archives': entries}, indent=2) + '\n')
    for entry in entries:
        rel = entry['file']
        target = DEST / rel
        existing = SOURCE / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() and existing.stat().st_size == entry['size']:
            if digest(existing) != entry['sha256']:
                raise RuntimeError(f'Existing archive failed SHA-256: {existing}')
            os.symlink(existing, target)
        if not target.exists():
            hf_hub_download(repo_id='InternRobotics/InternData-N1', repo_type='dataset', revision=REV, filename=rel, local_dir=DEST)
        if target.stat().st_size != entry['size'] or digest(target) != entry['sha256']:
            raise RuntimeError(f'Archive failed verification: {target}')
        print(f"verified {rel}", flush=True)
    print('All 68 scene archives verified.', flush=True)


if __name__ == '__main__':
    main()
