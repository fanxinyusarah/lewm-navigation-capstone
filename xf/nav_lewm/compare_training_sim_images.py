"""Qualitative same-scene visual audit; viewpoints are not registered."""
import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

source = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f8/nav_waypoint8_val.h5')
out = Path('/scratch/xf810/lewm_runs/diagnostics/image_domain_audit_20261112')
out.mkdir(parents=True, exist_ok=False)
scenes = ['JF19kD82Mey', 'jtcxE69GiFV']
def txt(x): return x.decode() if isinstance(x, bytes) else str(x)
manifest = {'source': str(source), 'note': 'Unregistered viewpoints; qualitative only.', 'scenes': {}}
with h5py.File(source, 'r') as h:
    offsets, lengths = h['ep_offset'][:], h['ep_len'][:]
    for scene in scenes:
        eps = [(int(o), int(n)) for o, n in zip(offsets, lengths) if txt(h['scene_id'][int(o)]) == scene and n >= 4]
        if len(eps) < 8: raise ValueError(f'not enough episodes in {scene}')
        ids = np.linspace(0, len(eps)-1, 8, dtype=int)
        canvas = Image.new('RGB', (4*224, 2*250), 'white'); draw = ImageDraw.Draw(canvas)
        indices=[]
        for i,j in enumerate(ids):
            off,n=eps[j]; index=off+n//2; indices.append(index)
            rgb=np.asarray(h['pixels'][index]); image=Image.fromarray(rgb).convert('RGB')
            x=(i%4)*224; y=(i//4)*250; canvas.paste(image,(x,y)); draw.text((x+4,y+227),f'frame {index}',fill='black')
        canvas.save(out / f'{scene}_training.png')
        manifest['scenes'][scene]={'episode_count':len(eps),'frame_indices':indices,'simulator_gallery':f'/scratch/xf810/lewm_data/mp3d_validation_provisional/{scene}/validation_raw_gallery.png'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2),flush=True)
