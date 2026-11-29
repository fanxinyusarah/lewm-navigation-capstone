"""Local image correspondence and optional RGB-D relative translation."""

import base64
import math
import zlib

import cv2
import numpy as np


HEIGHT, WIDTH = 270, 480
FOCAL = WIDTH / (2 * math.tan(math.radians(68.) / 2))
INTRINSICS = np.array([[FOCAL, 0., (WIDTH - 1) / 2], [0., FOCAL, (HEIGHT - 1) / 2], [0., 0., 1.]])
RGB_WIDTH = 18
SCORE_NAMES = ('sift_displacement', 'orb_displacement', 'rgb_geometry', 'rgb_temporal',
               'depth_pnp_12cm', 'depth_pnp_calibrated')


def gray(observation):
    image = cv2.imdecode(np.frombuffer(base64.b64decode(observation['rgb_png_base64']), dtype=np.uint8),
                         cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (HEIGHT, WIDTH):
        raise ValueError('Unexpected goal image shape')
    return image


def descriptors(detector, image):
    points, desc = detector.detectAndCompute(image, None)
    return np.asarray([point.pt for point in points], dtype=np.float32).reshape(-1, 2), desc


def correspondences(current, goal, method, ratio):
    points, src = current
    target, dst = goal
    if src is None or dst is None or min(len(src), len(dst)) < 2:
        return points[:0], target[:0]
    matcher = cv2.BFMatcher(method)
    forward = matcher.knnMatch(src, dst, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(dst, src)}
    valid = [m for pair in forward if len(pair) == 2 for m, n in [pair]
             if m.distance < ratio * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    return points[[m.queryIdx for m in valid]], target[[m.trainIdx for m in valid]]


def coverage(points):
    return float(cv2.contourArea(cv2.convexHull(points))) / (WIDTH * HEIGHT)


def image_geometry(current, goal):
    """Return features normalized to image units, and a baseline shift score in pixels."""
    features = np.zeros(RGB_WIDTH // 2, dtype=np.float32)
    features[0] = math.log1p(len(current))
    if len(current) < 6:
        return features, None
    cv2.setRNGSeed(41)
    transform, mask = cv2.estimateAffinePartial2D(current, goal, method=cv2.RANSAC,
                                                ransacReprojThreshold=2.5, maxIters=600)
    if transform is None or mask is None:
        return features, None
    inliers = mask.ravel().astype(bool)
    src, dst = current[inliers], goal[inliers]
    if len(src) < 6 or not np.isfinite(transform).all():
        return features, None
    shift = np.linalg.norm(dst - src, axis=1)
    fitted = src @ transform[:, :2].T + transform[:, 2]
    scale = math.hypot(transform[0, 0], transform[1, 0])
    features[1:] = [
        1., len(src) / len(current), coverage(src), np.median(shift) / WIDTH,
        np.quantile(shift, .75) / WIDTH, np.median(np.linalg.norm(fitted - dst, axis=1)) / WIDTH,
        abs(math.atan2(transform[1, 0], transform[0, 0])), abs(math.log(max(scale, 1e-6))),
    ]
    return features, -float(np.median(shift))


def decode_depth(reply, observation):
    if any(reply[key] != observation[key] for key in ('position', 'forward')):
        raise ValueError('Depth and RGB were rendered at different poses')
    raw = zlib.decompress(base64.b64decode(reply['depth_mm_base64']))
    depth = np.frombuffer(raw, dtype='<u2').reshape(HEIGHT, WIDTH).astype(np.float32) / 1000.
    if not np.count_nonzero(depth):
        raise ValueError('Depth sensor returned an empty image')
    return depth


def estimate_translation(current, goal, depth):
    if len(current) < 12:
        return None
    xyz, targets, source = [], [], []
    for (x, y), target in zip(current, goal):
        ix, iy = int(round(float(x))), int(round(float(y)))
        if not 1 <= ix < WIDTH - 1 or not 1 <= iy < HEIGHT - 1:
            continue
        patch = depth[iy - 1:iy + 2, ix - 1:ix + 2]
        z = float(np.median(patch))
        if not .2 < z < 8. or float(np.ptp(patch)) > .20:
            continue
        xyz.append(((x - INTRINSICS[0, 2]) * z / FOCAL, (y - INTRINSICS[1, 2]) * z / FOCAL, z))
        source.append((x, y))
        targets.append(target)
    if len(xyz) < 12:
        return None
    xyz = np.asarray(xyz, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    cv2.setRNGSeed(41)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz, targets, INTRINSICS, None, iterationsCount=300,
                                                     reprojectionError=2.5, confidence=.995, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    if not ok or inliers is None or len(inliers) < 12 or len(inliers) / len(xyz) < .50:
        return None
    indices = inliers.ravel()
    source = np.asarray(source, dtype=np.float32)
    if min(coverage(source[indices]), coverage(targets[indices].astype(np.float32))) < .02:
        return None
    try:
        rvec, tvec = cv2.solvePnPRefineLM(xyz[indices], targets[indices], INTRINSICS, None, rvec, tvec)
        projected, _ = cv2.projectPoints(xyz[indices], rvec, tvec, INTRINSICS, None)
    except cv2.error:
        return None
    error = np.median(np.linalg.norm(projected[:, 0] - targets[indices], axis=-1))
    magnitude = float(np.linalg.norm(tvec))
    if not math.isfinite(magnitude) or not math.isfinite(error) or error > 2. or magnitude > 5.:
        return None
    return magnitude


class GoalMatcher:
    def __init__(self, goal):
        image = gray(goal)
        self.sift = cv2.SIFT_create(nfeatures=600)
        self.orb = cv2.ORB_create(nfeatures=750)
        self.goal_sift = descriptors(self.sift, image)
        self.goal_orb = descriptors(self.orb, image)

    def sift_pose(self, sim, observation):
        sift = correspondences(descriptors(self.sift, gray(observation)), self.goal_sift, cv2.NORM_L2, .75)
        if len(sift[0]) < 12:
            return None
        depth = decode_depth(sim.request('observe_depth'), observation)
        return estimate_translation(*sift, depth)

    def orb_pose(self, sim, observation, expected_matches):
        frame = gray(observation)
        points = correspondences(descriptors(self.orb, frame), self.goal_orb, cv2.NORM_HAMMING, .80)
        if len(points[0]) != expected_matches:
            raise ValueError('ORB matches do not reproduce the archived RGB frame')
        depth = decode_depth(sim.request('observe_depth'), observation)
        return estimate_translation(*points, depth)

    def measure(self, sim, observation):
        frame = gray(observation)
        sift = correspondences(descriptors(self.sift, frame), self.goal_sift, cv2.NORM_L2, .75)
        orb = correspondences(descriptors(self.orb, frame), self.goal_orb, cv2.NORM_HAMMING, .80)
        sift_features, sift_score = image_geometry(*sift)
        orb_features, orb_score = image_geometry(*orb)
        translation = None
        if len(sift[0]) >= 12:
            depth = decode_depth(sim.request('observe_depth'), observation)
            translation = estimate_translation(*sift, depth)
        return {'rgb': np.concatenate((sift_features, orb_features)).tolist(),
                'sift_displacement': sift_score, 'orb_displacement': orb_score, 'pnp_m': translation}
