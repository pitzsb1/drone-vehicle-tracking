"""Frame-ordered UAVDT ByteTrack adapter shared by tracking experiments."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pandas as pd
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

BOX = ['x1', 'y1', 'x2', 'y2']
TRACK_COLUMNS = ['sequence_id', 'frame_id', 'track_id', 'class_id', 'class_name',
                 *BOX, 'center_x', 'center_y', 'confidence']


class SequenceTracker:
    """Class-specific association with a sequence-local ID namespace."""

    def __init__(self, args: Mapping, names: Mapping, tracker_factory=BYTETracker):
        self.names = dict(names)
        self.trackers = {cls: tracker_factory(SimpleNamespace(**args)) for cls in names}
        self.ids = {}
        self.last_frame = 0

    def update(self, frame_id, boxes, height, width, image=None):
        """Accept Nx6 xyxy/score/class detections and optionally the current BGR image."""
        if frame_id != self.last_frame + 1:
            raise ValueError(f'Expected frame {self.last_frame + 1}, received {frame_id}')
        boxes = np.asarray(boxes, dtype=np.float32).reshape((-1, 6))
        if not np.isin(boxes[:, 5], list(self.names)).all():
            raise ValueError('Unknown detection class')
        rows = []
        for cls, tracker in self.trackers.items():
            cls_boxes = Boxes(boxes[boxes[:, 5] == cls], (height, width))
            tracks = tracker.update(cls_boxes, img=image).reshape((-1, 8))
            for left, top, right, bottom, local_id, confidence, output_cls, _ in tracks:
                if output_cls != cls:
                    raise ValueError('Tracker returned an unexpected class')
                x1, x2 = np.clip((left, right), 0, width)
                y1, y2 = np.clip((top, bottom), 0, height)
                if x2 <= x1 or y2 <= y1:
                    continue
                track_id = self.ids.setdefault((cls, int(local_id)), len(self.ids) + 1)
                rows.append((frame_id, track_id, cls, self.names[cls], x1, y1, x2, y2,
                             (x1 + x2) / 2, (y1 + y2) / 2, confidence))
        self.last_frame = frame_id
        return rows


def track_cache(frames, detections, args, names, tracker_factory=BYTETracker, image_for_frame=None):
    """Replay each cached frame. Future tracker factories may inject motion compensation."""
    detection_groups = {
        key: group.sort_values('detection_id')[[*BOX, 'confidence', 'class_id']].to_numpy()
        for key, group in detections.groupby(['sequence_id', 'frame_id'], sort=False)
    }
    rows = []
    empty = np.empty((0, 6))
    for sequence, group in frames.groupby('sequence_id', sort=False):
        tracker = SequenceTracker(args, names, tracker_factory)
        for frame in group.itertuples(index=False):
            key = (sequence, frame.frame_id)
            image = image_for_frame(frame) if image_for_frame else None
            rows.extend((sequence, *row) for row in tracker.update(
                frame.frame_id, detection_groups.get(key, empty),
                frame.image_height, frame.image_width, image))
    return pd.DataFrame(rows, columns=TRACK_COLUMNS)


def remove_ignored_tracks(tracks, regions):
    """Remove predictions strictly contained in a same-frame UAVDT ignore rectangle."""
    excluded = []
    for frame_id, ignore in regions.groupby('frame_id'):
        predicted = tracks.loc[tracks.frame_id.eq(frame_id)]
        region = ignore[['left', 'top', 'width', 'height']].to_numpy(dtype=float)
        region[:, 2:] += region[:, :2]
        boxes = predicted[BOX].to_numpy()
        contained = ((boxes[:, None, :2] > region[None, :, :2]).all(axis=2)
                     & (boxes[:, None, 2:] < region[None, :, 2:]).all(axis=2))
        excluded.extend(predicted.index[contained.any(axis=1)])
    return tracks.drop(index=excluded), len(excluded)


def trackeval_input(gt, prediction, frame_count):
    """Create TrackEval per-sequence arrays with frame-local IoU and dense track IDs."""
    from trackeval.datasets._base_dataset import _BaseDataset

    for table in (gt, prediction):
        if not table.frame_id.between(1, frame_count).all():
            raise ValueError('Annotation outside evaluated frame range')
        if table.duplicated(['frame_id', 'track_id']).any():
            raise ValueError('Duplicate track ID in a frame')
        boxes = table[BOX].to_numpy(dtype=float)
        if not np.isfinite(boxes).all() or not (boxes[:, 2:] > boxes[:, :2]).all():
            raise ValueError('Invalid evaluation box')

    def partition(table):
        mapped = {track_id: i for i, track_id in enumerate(sorted(table.track_id.unique()))}
        groups = {key: (group.track_id.map(mapped).to_numpy(dtype=int), group[BOX].to_numpy(dtype=float))
                  for key, group in table.groupby('frame_id', sort=False)}
        blank = (np.empty(0, dtype=int), np.empty((0, 4), dtype=float))
        return mapped, [groups.get(frame, blank) for frame in range(1, frame_count + 1)]

    gt_map, gt_groups = partition(gt)
    pred_map, pred_groups = partition(prediction)
    return dict(
        num_gt_ids=len(gt_map), num_tracker_ids=len(pred_map),
        num_gt_dets=len(gt), num_tracker_dets=len(prediction), num_timesteps=frame_count,
        gt_ids=[ids for ids, _ in gt_groups], tracker_ids=[ids for ids, _ in pred_groups],
        similarity_scores=[_BaseDataset._calculate_box_ious(a[1], b[1], box_format='x0y0x1y1')
                           for a, b in zip(gt_groups, pred_groups, strict=True)],
    )
