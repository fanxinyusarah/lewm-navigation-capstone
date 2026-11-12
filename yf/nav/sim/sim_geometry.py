"""Pure-numpy geometry shared by the Habitat bridge and the model-side planner (no habitat import).

Frames
  * canonical / NavDP local: x forward, y left, dtheta > 0 = left (CCW seen from above)  -- nav/navdp_geometry.py
  * NavDP world: Z-up, pose [x, y, yaw] with forward = (cos yaw, sin yaw)
  * Habitat: Y-up, the agent looks along -Z. We parametrise the agent heading h so that
        forward(h) = (-sin h, 0, -cos h),   rotation = quaternion(angle h about +Y)
    and h increases when the agent turns left.

NavDP camera (observation.camera_intrinsic / _extrinsic of the raw data, identical across trajectories checked):
  480 x 270 px, fx = 355.8 -> horizontal FOV ~ 68 deg, mounted 0.727 m above the base.
Pitch: the extrinsic suggested ~10.9 deg down, but render-vs-real alignment (nav/sim/check_render.py, pixel
correlation on a train and a val scene, sweep -10.9 ... -40) peaks sharply at 30 deg down, which is used here.
"""

import numpy as np

NAVDP_CAMERA = {
    "width": 480, "height": 270,
    "hfov_deg": float(np.degrees(2 * np.arctan(240 / 355.81464))),  # ~ 68.0
    "height_m": 0.72726566,
    "pitch_deg": -30.0,  # negative = looking down in Habitat; calibrated by check_render (see above)
}
IMG = 224


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- Habitat heading <-> vectors

def heading_to_forward(h):
    return np.array([-np.sin(h), 0.0, -np.cos(h)])


def forward_to_heading(f):
    return float(np.arctan2(-f[0], -f[2]))


def relative_motion(p0, h0, p1, h1):
    """Habitat positions / headings -> local [dx forward, dy left, dtheta] in the start frame (canonical)."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    f0 = heading_to_forward(h0)
    left0 = heading_to_forward(h0 + np.pi / 2)  # turning left by 90 deg points along the left axis
    return np.array([d @ f0, d @ left0, float(wrap(h1 - h0))])


# ---------------------------------------------------------------- waypoint execution plan

def arc_waypoint(step_m, dtheta):
    """Endpoint of a constant-curvature arc of length step_m turning by dtheta (chord at half the turn)."""
    return np.array([step_m * np.cos(dtheta / 2), step_m * np.sin(dtheta / 2), dtheta])


def waypoint_plan(dx, dy, dth):
    """Local waypoint -> (turn1, forward, turn2) such that turn1, straight forward, turn2 ends exactly at it.

    For an arc waypoint this is half-turn / chord / half-turn, i.e. the same endpoint as smooth turning; the
    model only sees the frame at the endpoint, so the path in between does not matter (except for collisions).
    """
    dist = float(np.hypot(dx, dy))
    turn1 = float(np.arctan2(dy, dx)) if dist > 1e-6 else 0.0
    return turn1, dist, float(wrap(dth - turn1))


def execute_plan_ideal(p, h, plan):
    """Apply (turn1, forward, turn2) without collisions; returns the new Habitat position and heading."""
    turn1, dist, turn2 = plan
    h1 = h + turn1
    p1 = np.asarray(p, float) + dist * heading_to_forward(h1)
    return p1, float(wrap(h1 + turn2))


# ---------------------------------------------------------------- NavDP world -> Habitat (calibrated)

def navdp_to_habitat_transforms():
    """The 8 axis-aligned candidates mapping NavDP world xy into Habitat's ground plane (X, Z).

    Each is (name, M) with [X, Z] = M @ [x, y], M orthogonal with entries in {0, +-1}. The right one is chosen
    empirically by nav/sim/check_render.py (rendered vs. real NavDP frame). Translation is assumed zero (the
    raw MP3D mesh keeps the dataset's world origin); check_render reports the residual.
    """
    out = []
    for rot in range(4):
        c, s = int(round(np.cos(rot * np.pi / 2))), int(round(np.sin(rot * np.pi / 2)))
        R = np.array([[c, -s], [s, c]])
        for mirror in (False, True):
            M = R @ (np.diag([1, -1]) if mirror else np.eye(2, dtype=int))
            out.append((f"rot{rot * 90}{'_mirror' if mirror else ''}", M.astype(float)))
    return out


def navdp_pose_to_habitat(xyyaw, M):
    """NavDP world [x, y, yaw] -> Habitat ground-plane position (X, Z) and heading h, under transform M."""
    x, y, yaw = xyyaw
    X, Z = M @ np.array([x, y])
    fX, fZ = M @ np.array([np.cos(yaw), np.sin(yaw)])
    return np.array([X, Z]), forward_to_heading(np.array([fX, 0.0, fZ]))


# ---------------------------------------------------------------- image preprocessing (as nav/convert_navdp.py)

def letterbox_array(rgb):
    """(H, W, 3) uint8 -> (224, 224, 3): longer side to 224, zero-padded -- identical to convert_navdp.letterbox."""
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    w, h = im.size
    s = IMG / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    out = np.zeros((IMG, IMG, 3), dtype=np.uint8)
    top, left = (IMG - nh) // 2, (IMG - nw) // 2
    out[top: top + nh, left: left + nw] = np.asarray(im)
    return out
