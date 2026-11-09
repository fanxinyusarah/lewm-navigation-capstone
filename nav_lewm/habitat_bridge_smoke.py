"""Exercise the Habitat bridge protocol in its native Python environment."""
import base64
import json
import math
import subprocess
import sys
from pathlib import Path

root = Path('/scratch/xf810/lewm_data/habitat_planning_smoke')
out = root / 'bridge_smoke.json'
if out.exists():
    raise FileExistsError(out)
proc = subprocess.Popen([sys.executable, '-u', str(root / 'habitat_bridge.py')],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def receive():
    for line in proc.stdout:
        if line.startswith('LEWM_BRIDGE:'):
            return json.loads(line.removeprefix('LEWM_BRIDGE:'))
    raise RuntimeError(f'bridge stopped unexpectedly: {proc.poll()}')


def request(**cmd):
    proc.stdin.write(json.dumps(cmd) + '\n')
    proc.stdin.flush()
    r = receive()
    if not r.get('ok'):
        raise RuntimeError(str(r))
    return r


try:
    assert receive()['ready']
    start = request(op='observe')
    request(op='save', name='start')
    moved = request(op='step', turn=1)
    restored = request(op='restore', name='start')
    request(op='close')
    proc.wait(timeout=10)
    if proc.returncode != 0:
        raise RuntimeError(f'bridge exit={proc.returncode}')
    same_frame = base64.b64decode(start['rgb_png_base64']) == base64.b64decode(restored['rgb_png_base64'])
    same_position = all(abs(x-y) < 1e-5 for x, y in zip(start['position'], restored['position']))
    motion = moved['realized_forward_left_yaw']
    if not same_frame or not same_position or abs(motion[2] - math.radians(10)) > 1e-3:
        raise RuntimeError('snapshot/restore or yaw alignment failed')
    result = {'snapshot_restores_image': same_frame, 'snapshot_restores_position': same_position,
              'realized_forward_left_yaw': motion, 'requested_turn_degrees': 10,
              'scene': 'Habitat apartment_1; infrastructure only', 'model_planning_tested': False}
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
finally:
    if proc.poll() is None:
        proc.terminate()
