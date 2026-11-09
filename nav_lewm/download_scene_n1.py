"""Download and verify the approved Scene-N1 archive without printing tokens.

Only archive filenames are sampled; no scene is extracted, rendered or used
for model selection here. Split and simulator compatibility are later checks.
"""
import hashlib
import json
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

root = Path('/scratch/xf810/lewm_data/scene_n1_official')
root.mkdir(parents=True, exist_ok=True)
result_path = root / 'archive_audit.json'
if result_path.exists():
    raise FileExistsError(result_path)
repo, filename = 'InternRobotics/Scene-N1', 'mp3d_n1.tar.gz'
meta = get_hf_file_metadata(hf_hub_url(repo, filename, repo_type='dataset'))
file = Path(hf_hub_download(repo_id=repo, filename=filename, repo_type='dataset', local_dir=str(root)))
if file.stat().st_size != meta.size:
    raise ValueError('downloaded archive size mismatch')
hasher = hashlib.sha256()
with file.open('rb') as f:
    for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
        hasher.update(block)
digest = hasher.hexdigest()
etag = (meta.etag or '').strip('"')
verified = bool(re.fullmatch('[a-f0-9]{64}', etag)) and digest == etag
if re.fullmatch('[a-f0-9]{64}', etag) and not verified:
    raise ValueError('sha256 does not match repository etag')
sample, extensions = [], Counter()
with tarfile.open(file, 'r|gz') as tar:
    for i, member in enumerate(tar):
        if member.isfile():
            extensions[Path(member.name).suffix.lower()] += 1
            if len(sample) < 30:
                sample.append(member.name)
        if i >= 1499:
            break
result = {'repo': repo, 'filename': filename, 'path': str(file), 'size_bytes': file.stat().st_size,
          'sha256': digest, 'repository_etag': etag, 'sha256_verified_against_etag': verified,
          'first_1500_tar_entries_sample_extensions': dict(extensions), 'sample_files': sample,
          'note': 'Only initial filenames inspected; do not infer full scene coverage, split, or Habitat compatibility.'}
result_path.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
