"""Standalone ByteTrack multi-object tracker using only numpy and lapx.

Provides ``KalmanFilterXYAH``, ``STrack``, and ``ByteTrack`` with a per-instance
track ID counter so concurrent or sequential video jobs never leak track IDs.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import lap
import numpy as np


class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class KalmanFilterXYAH:
    """8-state constant-velocity Kalman filter in ``[cx, cy, a, h, vx, vy, va, vh]`` space."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean_pos = np.asarray(measurement, dtype=np.float64)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = mean_pos[3]
        std = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def multi_predict(
        self, means: np.ndarray, covariances: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(means) == 0:
            return means, covariances

        h = np.maximum(means[:, 3], 1e-3)
        std_pos = np.stack(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                np.full_like(h, 1e-2),
                self._std_weight_position * h,
            ],
            axis=1,
        )
        std_vel = np.stack(
            [
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                np.full_like(h, 1e-5),
                self._std_weight_velocity * h,
            ],
            axis=1,
        )
        sqr = np.square(np.concatenate([std_pos, std_vel], axis=1))
        motion_cov = np.zeros((len(means), 8, 8), dtype=np.float64)
        idx = np.arange(8)
        motion_cov[:, idx, idx] = sqr

        next_means = means @ self._motion_mat.T
        next_covs = self._motion_mat @ covariances @ self._motion_mat.T + motion_cov
        return next_means, next_covs

    def _innovation_cov(self, mean: np.ndarray) -> np.ndarray:
        h = max(float(mean[3]), 1e-3)
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        return np.diag(np.square(std))

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        innovation_cov = self._innovation_cov(mean)
        proj_mean = self._update_mat @ mean
        proj_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return proj_mean, proj_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        innovation_cov = self._innovation_cov(mean)
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        rhs = (covariance @ self._update_mat.T).T
        try:
            chol = np.linalg.cholesky(projected_cov)
            # Solve projected_cov @ K.T = H @ covariance via two triangular solves (pure numpy).
            y = np.linalg.solve(chol, rhs)
            kalman_gain = np.linalg.solve(chol.T, y).T
        except np.linalg.LinAlgError:
            reg = projected_cov + 1e-6 * np.eye(4, dtype=np.float64)
            kalman_gain = np.linalg.solve(reg, rhs).T

        innovation = np.asarray(measurement, dtype=np.float64) - projected_mean
        new_mean = mean + kalman_gain @ innovation
        # Joseph stabilized covariance update keeps covariance symmetric positive-definite.
        i_kh = np.eye(covariance.shape[0], dtype=np.float64) - kalman_gain @ self._update_mat
        new_covariance = i_kh @ covariance @ i_kh.T + kalman_gain @ innovation_cov @ kalman_gain.T
        return new_mean, new_covariance


def _tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
    x, y, w, h = tlwh
    cx = x + w * 0.5
    cy = y + h * 0.5
    aspect = w / max(h, 1e-6)
    return np.array([cx, cy, aspect, h], dtype=np.float64)


def _xyah_to_tlwh(mean: np.ndarray) -> np.ndarray:
    cx, cy, aspect, h = mean[:4]
    w = aspect * h
    return np.array([cx - w * 0.5, cy - h * 0.5, w, h], dtype=np.float32)


def _xyxy_to_tlwh(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    return np.array([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], dtype=np.float32)


def _tlwh_to_xyxy(tlwh: np.ndarray) -> np.ndarray:
    x, y, w, h = tlwh
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def _compute_ious(atlbrs: np.ndarray, btlbrs: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix between ``(M, 4)`` and ``(N, 4)`` xyxy boxes."""
    if len(atlbrs) == 0 or len(btlbrs) == 0:
        return np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float32)

    a = np.asarray(atlbrs, dtype=np.float64)
    b = np.asarray(btlbrs, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


class STrack:
    """Single object track managed by :class:`ByteTrack`."""

    def __init__(
        self,
        tlwh: np.ndarray,
        score: float,
        cls: float,
        idx: int = -1,
    ) -> None:
        self._tlwh = np.asarray(tlwh, dtype=np.float32)
        self.kalman_filter: Optional[KalmanFilterXYAH] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None
        self.state: int = TrackState.New
        self.is_activated: bool = False
        self.track_id: int = 0
        self.frame_id: int = 0
        self.start_frame: int = 0
        self.tracklet_len: int = 0
        self.score: float = float(score)
        self.cls: float = float(cls)
        self.idx: int = int(idx)

    @property
    def end_frame(self) -> int:
        return self.frame_id

    @property
    def tlwh(self) -> np.ndarray:
        if self.mean is None:
            return self._tlwh.copy()
        return _xyah_to_tlwh(self.mean)

    @property
    def xyxy(self) -> np.ndarray:
        return _tlwh_to_xyxy(self.tlwh)

    @property
    def result(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy
        return np.array(
            [x1, y1, x2, y2, self.track_id, self.score, self.cls, self.idx],
            dtype=np.float32,
        )

    def activate(self, kalman_filter: KalmanFilterXYAH, frame_id: int, track_id: int) -> None:
        self.kalman_filter = kalman_filter
        self.track_id = track_id
        self.mean, self.covariance = self.kalman_filter.initiate(_tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: STrack, frame_id: int) -> None:
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, _tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score
        self.cls = new_track.cls
        self.idx = new_track.idx

    def update(self, new_track: STrack, frame_id: int) -> None:
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, _tlwh_to_xyah(new_track.tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.cls = new_track.cls
        self.idx = new_track.idx

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed

    @staticmethod
    def multi_predict(stracks: List[STrack], kalman_filter: KalmanFilterXYAH) -> None:
        if not stracks:
            return
        means = np.asarray([st.mean for st in stracks], dtype=np.float64)
        covs = np.asarray([st.covariance for st in stracks], dtype=np.float64)
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                means[i, 7] = 0.0
        next_means, next_covs = kalman_filter.multi_predict(means, covs)
        for st, m, c in zip(stracks, next_means, next_covs):
            st.mean = m
            st.covariance = c


def _iou_distance(
    atracks: List[STrack],
    btracks: List[STrack],
    fuse_score: bool = False,
) -> np.ndarray:
    if not atracks or not btracks:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float32)
    atlbrs = np.asarray([t.xyxy for t in atracks], dtype=np.float32)
    btlbrs = np.asarray([t.xyxy for t in btracks], dtype=np.float32)
    ious = _compute_ious(atlbrs, btlbrs)
    if fuse_score:
        scores = np.asarray([t.score for t in btracks], dtype=np.float32)[None, :]
        ious = ious * scores
    return 1.0 - ious


def _linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if cost_matrix.size == 0:
        return (
            [],
            list(range(cost_matrix.shape[0])),
            list(range(cost_matrix.shape[1])),
        )
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches = [(ix, mx) for ix, mx in enumerate(x) if mx >= 0]
    unmatched_a = [ix for ix, mx in enumerate(x) if mx < 0]
    unmatched_b = [iy for iy, my in enumerate(y) if my < 0]
    return matches, unmatched_a, unmatched_b


def _join_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    exists = {t.track_id for t in tlista}
    res = list(tlista)
    for t in tlistb:
        if t.track_id not in exists:
            exists.add(t.track_id)
            res.append(t)
    return res


def _sub_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    remove_ids = {t.track_id for t in tlistb}
    return [t for t in tlista if t.track_id not in remove_ids]


def _remove_duplicate_stracks(
    stracksa: List[STrack], stracksb: List[STrack]
) -> Tuple[List[STrack], List[STrack]]:
    if not stracksa or not stracksb:
        return stracksa, stracksb
    pdist = _iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa: set[int] = set()
    dupb: set[int] = set()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.add(int(q))
        else:
            dupa.add(int(p))
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb


class ByteTrack:
    """Two-stage ByteTrack tracker with pure IoU matching (configurable ``fuse_score``)."""

    def __init__(
        self,
        track_high_thresh: float,
        track_low_thresh: float,
        new_track_thresh: float,
        track_buffer: int = 60,
        match_thresh: float = 0.75,
        fuse_score: bool = False,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.max_time_lost = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.fuse_score = bool(fuse_score)

        self.kalman_filter = KalmanFilterXYAH()
        self.frame_id: int = 0
        self._count: int = 0
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []

    def _next_id(self) -> int:
        self._count += 1
        return self._count

    def _init_tracks(self, xyxy: np.ndarray, scores: np.ndarray, cls: np.ndarray, idxs: np.ndarray) -> List[STrack]:
        return [
            STrack(_xyxy_to_tlwh(box), float(s), float(c), int(i))
            for box, s, c, i in zip(xyxy, scores, cls, idxs)
        ]

    def update(
        self,
        det: Any,
        frame: Optional[np.ndarray] = None,
        include_new_unconfirmed: bool = False,
    ) -> np.ndarray:
        """Advance tracking by one frame and return tracks ``(M, 8)``.

        Columns of the returned array are ``[x1, y1, x2, y2, track_id, score, cls, idx]``.
        When ``include_new_unconfirmed`` is True, also includes tracks initialized on the
        current frame that are not yet confirmed so callers preserve their assigned IDs
        without reading private tracker state.
        """
        self.frame_id += 1
        activated_stracks: List[STrack] = []
        refind_stracks: List[STrack] = []
        lost_stracks: List[STrack] = []
        removed_stracks: List[STrack] = []

        if det is None or len(det) == 0:
            xyxy = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            cls = np.empty((0,), dtype=np.float32)
        else:
            xyxy = np.asarray(det.xyxy, dtype=np.float32)
            scores = np.asarray(det.conf, dtype=np.float32)
            cls = np.asarray(det.cls, dtype=np.float32)

        all_idxs = np.arange(len(scores), dtype=np.int32)
        high_mask = scores >= self.track_high_thresh
        low_mask = (scores >= self.track_low_thresh) & (~high_mask)

        detections = self._init_tracks(xyxy[high_mask], scores[high_mask], cls[high_mask], all_idxs[high_mask])
        detections_second = self._init_tracks(xyxy[low_mask], scores[low_mask], cls[low_mask], all_idxs[low_mask])

        # Split existing tracked stracks into confirmed and unconfirmed.
        unconfirmed: List[STrack] = []
        tracked_stracks: List[STrack] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # Step 1: Match tracked + lost pool against high-score detections.
        strack_pool = _join_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool, self.kalman_filter)
        dists = _iou_distance(strack_pool, detections, fuse_score=self.fuse_score)
        matches, u_track, u_detection = _linear_assignment(dists, thresh=self.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det_track = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det_track, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det_track, self.frame_id)
                refind_stracks.append(track)

        # Step 2: Match remaining tracked tracks against low-score detections.
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = _iou_distance(r_tracked_stracks, detections_second, fuse_score=False)
        matches, u_track_second, _ = _linear_assignment(dists, thresh=0.5)

        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det_track = detections_second[idet]
            track.update(det_track, self.frame_id)
            activated_stracks.append(track)

        for it in u_track_second:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # Step 3: Match remaining high-score detections against unconfirmed tracks.
        remaining_detections = [detections[i] for i in u_detection]
        dists = _iou_distance(unconfirmed, remaining_detections, fuse_score=self.fuse_score)
        matches, u_unconfirmed, u_detection_final = _linear_assignment(dists, thresh=0.7)

        for itracked, idet in matches:
            unconfirmed[itracked].update(remaining_detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # Step 4: Initialize new tracks for still-unmatched high-score detections.
        for inew in u_detection_final:
            track = remaining_detections[inew]
            if track.score < self.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id, self._next_id())
            activated_stracks.append(track)

        # Step 5: Remove lost tracks past buffer limit.
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = _join_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = _join_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = _sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = _sub_stracks(self.lost_stracks, removed_stracks)
        self.tracked_stracks, self.lost_stracks = _remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        output = [
            t.result
            for t in self.tracked_stracks
            if t.is_activated or (include_new_unconfirmed and t.start_frame == self.frame_id)
        ]
        if not output:
            return np.empty((0, 8), dtype=np.float32)
        return np.asarray(output, dtype=np.float32)
