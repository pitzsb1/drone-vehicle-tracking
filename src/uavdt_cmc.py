"""Background optical flow and affine compensation for UAVDT ByteTrack."""

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

IDENTITY = np.eye(2, 3, dtype=np.float64)
PARAMS = dict(width=512, foreground_conf=0.25, mask_margin=5, corners=350, quality=0.01,
              min_distance=7, lk_window=21, lk_levels=3, fb_limit=1.0, ransac_px=3.0,
              ransac_iterations=2000, ransac_confidence=0.99, refine_iterations=10,
              min_points=12, min_inliers=10, min_inlier_ratio=0.55, min_grid_cells=4,
              max_translation_ratio=0.10, max_rotation_deg=8.0, scale_min=0.90,
              scale_max=1.10, min_overlap=0.90)


def prepare(image, boxes, p=PARAMS):
    """Resize frame and mask confident observed vehicles, using the cached detections."""
    h, w = image.shape[:2]
    width = min(p['width'], w)
    height = round(h * width / w)
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (width, height),
                      interpolation=cv2.INTER_AREA)
    ratio = np.array([width / w, height / h])
    mask = np.full(gray.shape, 255, np.uint8)
    margin = p['mask_margin']
    for x1, y1, x2, y2 in boxes:
        a, b = np.floor(np.array([x1, y1]) * ratio).astype(int) - margin
        c, d = np.ceil(np.array([x2, y2]) * ratio).astype(int) + margin
        mask[max(0, b):min(height, d + 1), max(0, a):min(width, c + 1)] = 0
    return gray, mask, ratio


def estimate(previous, current, p=PARAMS):
    """Estimate a previous-to-current similarity affine and return diagnostics."""
    gray, mask, ratio = previous
    now, current_mask, current_ratio = current
    if gray.shape != now.shape:
        raise ValueError('Frame resolution changed within a sequence')
    points = cv2.goodFeaturesToTrack(gray, p['corners'], p['quality'], p['min_distance'], mask=mask)
    start = np.empty((0, 2))
    end = np.empty((0, 2))
    accepted = np.zeros(0, dtype=bool)
    stats = dict(features=0 if points is None else len(points), matches=0, inliers=0,
                 inlier_ratio=0., grid_cells=0, tx=np.nan, ty=np.nan, rotation_deg=np.nan,
                 scale=np.nan, reprojection_px=np.nan, overlap_fraction=np.nan, reason='too_few_features',
                 brightness_delta=float(now.mean()-gray.mean()),
                 foreground_mask_fraction=float(1-(mask>0).mean()))
    if points is None or len(points) < p['min_points']:
        return IDENTITY.copy(), stats, (start, end, accepted)
    lk = dict(winSize=(p['lk_window'],)*2, maxLevel=p['lk_levels'],
              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01))
    forward, good, _ = cv2.calcOpticalFlowPyrLK(gray, now, points, None, **lk)
    if forward is None or good is None:
        stats['reason'] = 'forward_flow_failed'
        return IDENTITY.copy(), stats, (start, end, accepted)
    original = points.reshape(-1, 2)
    forward = forward.reshape(-1, 2)
    valid = good.ravel().astype(bool) & np.isfinite(forward).all(axis=1)
    original, forward = original[valid], forward[valid]
    if len(forward):
        backward, good_back, _ = cv2.calcOpticalFlowPyrLK(
            now, gray, forward.reshape(-1, 1, 2), None, **lk)
        if backward is not None and good_back is not None:
            xy = forward.round().astype(int)
            height, width = now.shape
            inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
            foreground_ok = np.zeros(len(xy), dtype=bool)
            foreground_ok[inside] = current_mask[xy[inside, 1], xy[inside, 0]] != 0
            keep = (good_back.ravel().astype(bool) & foreground_ok
                    & (np.linalg.norm(backward.reshape(-1, 2)-original, axis=1) <= p['fb_limit']))
            start, end = original[keep] / ratio, forward[keep] / current_ratio
    stats['matches'] = len(start)
    accepted = np.zeros(len(start), dtype=bool)
    stats['reason'] = 'too_few_consistent_matches'
    if len(start) < p['min_points']:
        return IDENTITY.copy(), stats, (start, end, accepted)
    matrix, inliers = cv2.estimateAffinePartial2D(
        start, end, method=cv2.RANSAC, ransacReprojThreshold=p['ransac_px'],
        maxIters=p['ransac_iterations'], confidence=p['ransac_confidence'],
        refineIters=p['refine_iterations'])
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        stats['reason'] = 'ransac_failed'
        return IDENTITY.copy(), stats, (start, end, accepted)
    accepted = inliers.ravel().astype(bool)
    h, w = np.array(gray.shape) / ratio[::-1]
    cells = np.clip((start[accepted] * [4/w, 4/h]).astype(int), 0, 3)
    a, b = matrix[0, 0], matrix[1, 0]
    stats.update(inliers=int(accepted.sum()), inlier_ratio=float(accepted.mean()),
                 grid_cells=len(set(map(tuple, cells))),
                 tx=float(matrix[0, 2]), ty=float(matrix[1, 2]),
                 rotation_deg=float(np.degrees(np.arctan2(b, a))), scale=float(np.hypot(a, b)))
    if accepted.any():
        stats['reprojection_px'] = float(np.median(np.linalg.norm(
            start[accepted] @ matrix[:, :2].T + matrix[:, 2] - end[accepted], axis=1)))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    transformed = (corners @ matrix[:, :2].T + matrix[:, 2]).astype(np.float32)
    area, _ = cv2.intersectConvexConvex(corners, transformed)
    stats['overlap_fraction'] = area / (w*h)
    checks = [
        (stats['inliers'] >= p['min_inliers'], 'too_few_inliers'),
        (stats['inlier_ratio'] >= p['min_inlier_ratio'], 'low_inlier_ratio'),
        (stats['grid_cells'] >= p['min_grid_cells'], 'spatially_concentrated'),
        (p['scale_min'] <= stats['scale'] <= p['scale_max'], 'unreasonable_scale'),
        (abs(stats['rotation_deg']) <= p['max_rotation_deg'], 'unreasonable_rotation'),
        (np.linalg.norm(matrix[:, 2]) <= p['max_translation_ratio'] * np.hypot(w, h),
         'unreasonable_translation'),
        (stats['overlap_fraction'] >= p['min_overlap'], 'low_frame_overlap'),
    ]
    stats['reason'] = next((reason for valid, reason in checks if not valid), 'accepted')
    return (matrix if stats['reason'] == 'accepted' else IDENTITY.copy()), stats, (start, end, accepted)


class MotionByteTracker(BYTETracker):
    """Apply camera motion after Kalman prediction, before ByteTrack association."""

    def __init__(self, args):
        super().__init__(args)
        self.transformed_states = 0

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        # BYTETracker's Kalman state is XYAH. Preserve aspect and apply isotropic
        # scale to h; the generic XYWH multi_gmc implementation cannot do this.
        if img is None or np.array_equal(img, IDENTITY):
            return
        linear = img[:, :2]
        scale = np.linalg.norm(linear[:, 0])
        jacobian = np.eye(8)
        jacobian[:2, :2] = jacobian[4:6, 4:6] = linear
        jacobian[3, 3] = jacobian[7, 7] = scale
        for track in (*strack_pool, *unconfirmed):
            track.mean = jacobian @ track.mean
            track.mean[:2] += img[:, 2]
            track.covariance = jacobian @ track.covariance @ jacobian.T
            self.transformed_states += 1
