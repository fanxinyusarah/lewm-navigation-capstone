"""Fetch official Habitat test assets for interface smoke tests only."""
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path('/scratch/xf810/lewm_data/habitat_planning_smoke')
ROOT.mkdir(parents=True, exist_ok=True)
result = {}
for filename in ('apartment_1.glb', 'apartment_1.navmesh'):
    path = Path(hf_hub_download(repo_id='ai-habitat/habitat_test_scenes', repo_type='dataset',
                                filename=filename, local_dir=ROOT, token=False))
    result[filename] = {'path': str(path), 'bytes': path.stat().st_size}
(ROOT / 'source.json').write_text(json.dumps({'source': 'ai-habitat/habitat_test_scenes',
    'purpose': 'Habitat interface smoke only; not MP3D benchmark', 'files': result}, indent=2)+'\n')
print(json.dumps(result, indent=2), flush=True)
