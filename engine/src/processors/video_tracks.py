"""Track data structures, candidate pools, interpolation, and whitelist inheritance."""
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .base import DEFAULT_REVIEW_THRESHOLD
from .video_io import RedactionTarget, TRACK_BOXES_VERSION

logger = logging.getLogger(__name__)

# Hold blur around detected frames (200 ms).
# A face can be visible just before and after it's detected.
TRACK_HOLD_MS = 200

# Maximum time dropout to bridge with linear interpolation: two hold windows (400 ms).
# Why: such a gap already has a held box on every frame, so filling it keeps one track; interpolating moves that box
# with the object instead of freezing it. Longer gaps still split the track and are recorded in gap_ranges.
MAX_INTERPOLATION_GAP_MS = 2 * TRACK_HOLD_MS

# Plate crops read by OCR: 5 per track, one from each fifth of the track (CandidatePool.pick), ranked by width x
# sharpness (Laplacian variance).
# Why: the first frames of a track are usually the plate coming into view, small or half hidden; read alone they gave
# garbage that made a long track on the owner's plate count as a stranger (video bench, 2026-11-20). Width alone then
# picked the owner's 16.6 s track's 5 widest crops from one motion-blurred stretch, none readable, so the owner's
# plate stayed blurred; over the dashcam clips, one crop per fifth by width x sharpness matched the most owner frames
# of the rules tried (width, confidence, the face quality score) and no stranger plate (2026-12-06).
PLATE_OCR_CANDIDATES = 5

# Face crops compared by ArcFace for the whitelist: 3 per track, one from each third of the track
# (CandidatePool.pick), ranked by the track's quality score. Each crop is aligned with YuNet when possible, else resized
# (FaceEmbedder.extract_embedding).
# Why: a single crop missed owners caught at a bad angle in that one frame. Preferring crops YuNet can align
# changed no result on the video bench (2026-11-25), so the pool order alone decides. Thirds instead of the 3 best
# windows changed no face match on the phone clips (2026-12-06); faces share the pool's rule with plates.
FACE_ARCFACE_CANDIDATES = 3

# Time window for the pool: it keeps the best crop of each 500 ms window.
# Why: the crops compared come from different moments instead of neighbouring, near-identical frames.
CANDIDATE_WINDOW_MS = 500

# Windows a pool holds before neighbouring windows merge (the window doubles and the better crop of each pair stays).
# Why: bounds memory on a track that lasts minutes (a parked car) while still covering its whole length; 60 windows
# is 30 s at 500 ms, longer than every track on the video bench.
MAX_POOL_WINDOWS = 60

# Maximum temporal gap in milliseconds to bridge between track pieces during whitelist inheritance.
# Why: replaces the old 15-45 frame clamp (which shrank the gap to 0.9 s at 50 fps and stretched it past 1.5 s
# below 10 fps) with a consistent 1.5-second physical time window across all frame rates.
INHERIT_MAX_GAP_MS = 1500

# Near temporal gap in milliseconds allowed when bounding boxes do not overlap in IoU but center distance is within tolerance.
# Why: allows bridging pieces when an object moves quickly during a brief occlusion (up to 1.0 s) if spatial center distance remains bounded.
INHERIT_NEAR_GAP_MS = 1000

# Maximum duration in milliseconds of concurrent/overlapping frames considered for Case C duplicate track inheritance.
# Why: tracker splits or re-identifications can create brief parallel tracks for up to 0.5 s (replaces hardcoded 15 frames).
INHERIT_OVERLAP_MS = 500

# Minimum IoU required to connect sequential track pieces in Case A and B without distance restriction.
# Why: spatial overlap between consecutive pieces of the same trajectory indicates the object remained in the same position.
INHERIT_MIN_IOU = 0.10

# Minimum IoU on common frames required for concurrent track pieces in Case C.
# Why: concurrent tracks in the same time frame must significantly overlap spatially to ensure they represent the same physical entity.
INHERIT_OVERLAP_MIN_IOU = 0.25

# Center distance tolerance factor relative to the seed bounding box size.
# Why: larger objects move across more pixels per frame than smaller ones when in motion.
INHERIT_CENTER_DIST_FACTOR = 1.5

# Distance floor in pixels for license plate inheritance.
# Why: plate boxes are small, so 1.5x their size is too tight to bridge camera shake and bumps between pieces;
# plates always get at least this much centre-distance tolerance.
PLATE_INHERIT_MIN_DIST_PX = 90

# Characters in a row a plate piece must share with a whitelisted plate to inherit its whitelist status.
# Why: a piece that read nothing could inherit before, so an unreadable stranger plate next to the owner's was left
# unblurred (seen when inheritance was chained: 33 stranger frames on plate-test1). The province code and vehicle
# series are already ~4 characters many local cars share, so the piece must also agree on part of the number.
# 5 kept the owner as well as before and no new stranger frame on the dashcam clips; 6 gained nothing over a direct
# match (2026-12-06).
PLATE_INHERIT_MIN_SHARED_CHARS = 5

# Distance floor in pixels for face inheritance.
# Why: people standing side by side are often less than 90 px apart, so faces have no artificial floor.
FACE_INHERIT_MIN_DIST_PX = 0

# Minimum similarity threshold below which a face track is explicitly blocked from inheriting whitelist status.
# Why: a track piece scoring below 0.30 against all whitelist references clearly depicts someone else.
FACE_INHERIT_BLOCK_SIMILARITY = 0.30


def hold_frames_for_fps(fps: float) -> int:
    """Calculate hold frames around detected frames based on video frame rate."""
    return max(1, round(fps * TRACK_HOLD_MS / 1000))


def max_gap_frames_for_fps(fps: float) -> int:
    """Calculate maximum gap frames to bridge based on video frame rate."""
    return max(1, round(fps * MAX_INTERPOLATION_GAP_MS / 1000))


def frames_for_ms(fps: float, ms: int) -> int:
    """Convert a duration in milliseconds to a frame count at the given frame rate."""
    return max(1, round(fps * ms / 1000))


def shares_plate_run(text: Optional[str], plates: Set[str], run: int) -> bool:
    """True when `text` contains `run` characters in a row that also appear in a row in one of `plates`.

    Both sides are normalized plate texts (PlateWhitelistManager.normalize_whitelist / evaluate_plate).
    """
    if not text or len(text) < run:
        return False
    return any(text[i:i + run] in plate for plate in plates for i in range(len(text) - run + 1))


def _box_iou(b1: List[int], b2: List[int]) -> float:
    """Calculate Intersection over Union (IoU) of two bounding boxes."""
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _box_center_dist(b1: List[int], b2: List[int]) -> float:
    """Calculate Euclidean distance between bounding box centers."""
    cx1 = (b1[0] + b1[2]) / 2.0
    cy1 = (b1[1] + b1[3]) / 2.0
    cx2 = (b2[0] + b2[2]) / 2.0
    cy2 = (b2[1] + b2[3]) / 2.0
    return float(math.hypot(cx1 - cx2, cy1 - cy2))


def _crop_sharpness(roi: Optional[np.ndarray]) -> float:
    """Return Laplacian variance sharpness of a BGR crop (0.0 for None or empty crops)."""
    if roi is None or roi.size == 0:
        return 0.0
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


@dataclass
class TrackDetection:
    """Detection state for an object in a specific video frame."""
    frame_idx: int
    frame_ms: int
    box: List[int]  # [x1, y1, x2, y2]
    confidence: float
    is_interpolated: bool = False


@dataclass
class CropCandidate:
    """A crop kept for whitelist matching, with the frame it came from.

    score: ranking value inside a CandidatePool (width x sharpness for plates, quality score for faces).
    """
    frame_idx: int
    frame_ms: int
    crop: np.ndarray
    score: float = 0.0


class CandidatePool:
    """A track's candidate crops for whitelist matching: the best crop of every time window, plus its best n overall.

    pick() returns the n crops to compare: the track's windows are split into n equal parts by time and the best crop
    of each part is taken, so the crops cover the whole track. A track with fewer than n windows gets its best crops
    overall (windows first, then the rest of the top n), so short tracks are still compared n times.
    Why: ranking the whole track at once can spend every attempt on one stretch, which on a long track may be the one
    where the object is blurred (see PLATE_OCR_CANDIDATES).
    """

    def __init__(self, n: int, window_ms: int = CANDIDATE_WINDOW_MS, max_windows: int = MAX_POOL_WINDOWS) -> None:
        """A pool that picks `n` crops, keeping one per `window_ms` and merging windows past `max_windows`."""
        if n <= 0 or max_windows < n:
            raise ValueError(f"need 0 < n <= max_windows (got n={n}, max_windows={max_windows})")
        self._n: int = n
        self._window_ms: int = window_ms
        self._max_windows: int = max_windows
        self._by_window: Dict[int, CropCandidate] = {}
        self._top: List[CropCandidate] = []

    def add(self, frame_idx: int, frame_ms: int, crop: Optional[np.ndarray], score: float) -> None:
        """Keep the crop if it is the best of its time window or among the track's best n; ignore None/empty crops.

        Ties keep the earlier crop.
        """
        if crop is None or crop.size == 0:
            return

        window = frame_ms // self._window_ms
        keep_window = window not in self._by_window or score > self._by_window[window].score
        keep_top = len(self._top) < self._n or score > min(c.score for c in self._top)
        if not keep_window and not keep_top:
            return

        # One object shared by both parts, copied only when kept, so a rejected crop costs no memory.
        candidate = CropCandidate(frame_idx=frame_idx, frame_ms=frame_ms, crop=crop.copy(), score=score)

        if keep_window:
            self._by_window[window] = candidate
            if len(self._by_window) > self._max_windows:
                self._merge_windows()

        if keep_top:
            if len(self._top) >= self._n:
                self._top.remove(min(self._top, key=lambda c: c.score))
            self._top.append(candidate)

    def _merge_windows(self) -> None:
        """Double the window and keep the better crop of each merged pair (the earlier one on a tie)."""
        self._window_ms *= 2
        merged: Dict[int, CropCandidate] = {}
        for c in sorted(self._by_window.values(), key=lambda c: c.frame_ms):
            window = c.frame_ms // self._window_ms
            if window not in merged or c.score > merged[window].score:
                merged[window] = c
        self._by_window = merged

    def pick(self) -> List[CropCandidate]:
        """The crops to compare, best first: the best of each of n time parts, or the best overall for short tracks.

        Spread rule: when a part's best crop is in the window next to the previous part's pick (both at the border
        between them), the part's best crop further away is taken instead, if it has one.
        """
        windows = [self._by_window[w] for w in sorted(self._by_window)]
        if len(windows) < self._n:
            result = sorted(windows, key=lambda c: c.score, reverse=True)
            seen = {c.frame_idx for c in result}
            for c in sorted(self._top, key=lambda c: c.score, reverse=True):
                if c.frame_idx not in seen:
                    result.append(c)
                    seen.add(c.frame_idx)
            return result[: self._n]

        picks: List[CropCandidate] = []
        for i in range(self._n):
            part = windows[i * len(windows) // self._n:(i + 1) * len(windows) // self._n]
            ranked = sorted(part, key=lambda c: c.score, reverse=True)
            choice = ranked[0]
            if picks:
                prev_window = picks[-1].frame_ms // self._window_ms
                choice = next((c for c in ranked if c.frame_ms // self._window_ms > prev_window + 1), choice)
            picks.append(choice)
        return sorted(picks, key=lambda c: c.score, reverse=True)

    def __len__(self) -> int:
        """Return the number of unique crops held."""
        return len({id(c) for c in self._by_window.values()} | {id(c) for c in self._top})

    def clear(self) -> None:
        """Empty the pool to release crop memory."""
        self._by_window.clear()
        self._top.clear()


class Track:
    """Represents a continuous trajectory of a tracked face or license plate."""

    def __init__(self, track_id: int, label: str):
        self.track_id = track_id
        self.label = label
        self.detections: Dict[int, TrackDetection] = {}  # frame_idx -> TrackDetection
        self.held_boxes: Dict[int, List[int]] = {}  # frame_idx -> box [x1, y1, x2, y2]

        self.best_frame_idx: int = -1
        self.best_frame_ms: int = -1
        self.best_box: List[int] = [0, 0, 0, 0]
        self.best_confidence: float = -1.0
        self.best_quality_score: float = -1.0
        self.face_pool = CandidatePool(n=FACE_ARCFACE_CANDIDATES)
        self.has_embedding: bool = False
        self.plate_pool = CandidatePool(n=PLATE_OCR_CANDIDATES)
        self.plate_text: Optional[str] = None

        # Whitelist status per Contract §3 B2
        self.whitelisted: bool = False
        self.redacted: bool = True
        self.inherited_from: Optional[int] = None
        self.similarity: Optional[float] = None
        self.whitelist_ref: Optional[int] = None

        # Ranges per Contract §3 B2
        self.low_confidence_ranges: List[List[int]] = []
        self.gap_ranges: List[List[int]] = []

    def add_detection(
        self,
        frame_idx: int,
        frame_ms: int,
        box: List[int],
        confidence: float,
        orig_w: int,
        orig_h: int,
        face_roi: Optional[np.ndarray] = None,
        plate_roi: Optional[np.ndarray] = None,
        sharpness: float = 0.0,
    ):
        """Add a raw detection from YOLO + ByteTrack and update best frame metrics."""
        det = TrackDetection(
            frame_idx=frame_idx,
            frame_ms=frame_ms,
            box=box,
            confidence=round(confidence, 4),
            is_interpolated=False,
        )
        self.detections[frame_idx] = det

        # Compute quality metric: favors high confidence, larger area, and Laplacian sharpness
        w_box = max(1, box[2] - box[0])
        h_box = max(1, box[3] - box[1])
        area = w_box * h_box
        norm_area = area / max(1, (orig_w * orig_h))
        norm_sharpness = min(1.0, max(0.0, sharpness / 150.0))

        quality_score = confidence * 0.5 + (norm_area ** 0.5) * 0.3 + norm_sharpness * 0.2

        if quality_score > self.best_quality_score or self.best_frame_idx < 0:
            self.best_quality_score = quality_score
            self.best_confidence = round(confidence, 4)
            self.best_frame_idx = frame_idx
            self.best_frame_ms = frame_ms
            self.best_box = box
        if face_roi is not None and face_roi.size > 0:
            self.face_pool.add(frame_idx, frame_ms, face_roi, quality_score)
        if plate_roi is not None and plate_roi.size > 0:
            self.plate_pool.add(frame_idx, frame_ms, plate_roi, float(plate_roi.shape[1]) * sharpness)


class TrackManager:
    """Manages active tracks, performs linear interpolation, and builds contract summaries."""

    SPLIT_ID_START = 900000  # clear of tracker ids and the 500000+ ids of untracked boxes

    def __init__(self, fps: float, orig_w: int, orig_h: int):
        self.fps = fps if fps > 0 else 30.0
        self.orig_w = orig_w
        self.orig_h = orig_h
        self.tracks: Dict[int, Track] = {}
        # Tracker id -> id of its current piece. A tracker id lost for longer than the gap we fill in can come back on
        # a different object (ByteTrack keeps lost ids ~2 s and re-matches them by predicted position), so a long gap
        # starts a new piece and each piece gets its own allow-list decision. Pieces count up from SPLIT_ID_START.
        self._piece: Dict[int, int] = {}
        self._last_frame: Dict[int, int] = {}
        self._next_piece_id = self.SPLIT_ID_START

    def _piece_for(self, track_id: int, frame_idx: int) -> int:
        """The piece a detection of this tracker id belongs to; starts a new one after a gap longer than we fill in.

        The gap stays visible to the reviewer: it is recorded in the ended piece's gap_ranges, as interpolate_gaps
        does for a gap inside a track."""
        piece = self._piece.get(track_id, track_id)
        last = self._last_frame.get(piece)
        if last is not None and frame_idx - last - 1 > max_gap_frames_for_fps(self.fps):
            self.tracks[piece].gap_ranges.append([int(((last + 1) / self.fps) * 1000),
                                                  int(((frame_idx - 1) / self.fps) * 1000)])
            piece = self._next_piece_id
            self._next_piece_id += 1
            self._piece[track_id] = piece
        self._last_frame[piece] = frame_idx
        return piece

    def get_or_create_track(self, track_id: int, label: str) -> Track:
        if track_id not in self.tracks:
            self.tracks[track_id] = Track(track_id=track_id, label=label)
        return self.tracks[track_id]

    def has_track(self, track_id: int) -> bool:
        """Check if track ID (a tracker id or a piece id) is already registered in active tracks."""
        return self._piece.get(track_id, track_id) in self.tracks

    def add_detection(
        self,
        track_id: int,
        label: str,
        frame_idx: int,
        frame_ms: int,
        box: List[int],
        confidence: float,
        face_roi: Optional[np.ndarray] = None,
        plate_roi: Optional[np.ndarray] = None,
        sharpness: float = 0.0,
    ):
        track = self.get_or_create_track(self._piece_for(track_id, frame_idx), label)
        track.add_detection(
            frame_idx=frame_idx,
            frame_ms=frame_ms,
            box=box,
            confidence=confidence,
            orig_w=self.orig_w,
            orig_h=self.orig_h,
            face_roi=face_roi,
            plate_roi=plate_roi,
            sharpness=sharpness,
        )

    def interpolate_gaps(self, max_gap_frames: Optional[int] = None):
        """Bridge short tracking dropouts (<= max_gap_frames) via linear interpolation."""
        if max_gap_frames is None:
            max_gap_frames = max_gap_frames_for_fps(self.fps)
        for track in self.tracks.values():
            if len(track.detections) < 2:
                continue

            sorted_frames = sorted(track.detections.keys())
            for i in range(len(sorted_frames) - 1):
                f_curr = sorted_frames[i]
                f_next = sorted_frames[i + 1]
                gap = f_next - f_curr - 1

                if 1 <= gap <= max_gap_frames:
                    det_curr = track.detections[f_curr]
                    det_next = track.detections[f_next]
                    box_curr = det_curr.box
                    box_next = det_next.box
                    conf_curr = det_curr.confidence
                    conf_next = det_next.confidence

                    total_steps = f_next - f_curr
                    for step, f in enumerate(range(f_curr + 1, f_next), start=1):
                        alpha = step / float(total_steps)
                        ix1 = max(0, min(self.orig_w, int(round(box_curr[0] + alpha * (box_next[0] - box_curr[0])))))
                        iy1 = max(0, min(self.orig_h, int(round(box_curr[1] + alpha * (box_next[1] - box_curr[1])))))
                        ix2 = max(0, min(self.orig_w, int(round(box_curr[2] + alpha * (box_next[2] - box_curr[2])))))
                        iy2 = max(0, min(self.orig_h, int(round(box_curr[3] + alpha * (box_next[3] - box_curr[3])))))
                        iconf = round(conf_curr + alpha * (conf_next - conf_curr), 4)
                        f_ms = int((f / self.fps) * 1000)

                        track.detections[f] = TrackDetection(
                            frame_idx=f,
                            frame_ms=f_ms,
                            box=[ix1, iy1, ix2, iy2],
                            confidence=iconf,
                            is_interpolated=True,
                        )

                elif gap > max_gap_frames:
                    gap_start_ms = int(((f_curr + 1) / self.fps) * 1000)
                    gap_end_ms = int(((f_next - 1) / self.fps) * 1000)
                    track.gap_ranges.append([gap_start_ms, gap_end_ms])

    def compute_ranges(self, review_threshold: float):
        """Identify contiguous frame ranges where the model's own confidence fell below reviewThreshold.

        Filled frames (interpolate_gaps) are skipped and end a range: their confidence is blended between the frames
        around the dropout, and a track usually fades before it is lost, so counting them flagged every filled dropout
        as low confidence. A filled frame is still blurred; dropouts too long to fill are reported in gapRanges.
        """
        for track in self.tracks.values():
            if not track.detections:
                continue

            sorted_frames = sorted(track.detections.keys())
            low_conf_start_ms = None
            last_low_ms = None

            for f in sorted_frames:
                det = track.detections[f]
                if det.is_interpolated:
                    if low_conf_start_ms is not None and last_low_ms is not None:
                        track.low_confidence_ranges.append([low_conf_start_ms, last_low_ms])
                    low_conf_start_ms = None
                    last_low_ms = None
                    continue
                if det.confidence < review_threshold:
                    if low_conf_start_ms is None:
                        low_conf_start_ms = det.frame_ms
                    last_low_ms = det.frame_ms
                else:
                    if low_conf_start_ms is not None and last_low_ms is not None:
                        track.low_confidence_ranges.append([low_conf_start_ms, last_low_ms])
                        low_conf_start_ms = None
                        last_low_ms = None

            if low_conf_start_ms is not None and last_low_ms is not None:
                track.low_confidence_ranges.append([low_conf_start_ms, last_low_ms])

    def apply_holds(self, hold_frames: Optional[int] = None):
        """Hold blur around detected frames to prevent reveals when objects appear or disappear."""
        if hold_frames is None:
            hold_frames = hold_frames_for_fps(self.fps)
        if hold_frames <= 0:
            return

        for track in self.tracks.values():
            track.held_boxes.clear()
            if not track.detections:
                continue

            sorted_frames = sorted(track.detections.keys())
            runs: List[Tuple[int, int]] = []
            run_start = sorted_frames[0]
            run_end = sorted_frames[0]
            for f in sorted_frames[1:]:
                if f == run_end + 1:
                    run_end = f
                else:
                    runs.append((run_start, run_end))
                    run_start = f
                    run_end = f
            runs.append((run_start, run_end))

            for r_start, r_end in runs:
                first_box = track.detections[r_start].box
                last_box = track.detections[r_end].box

                # Frames run_start - hold .. run_start - 1 hold the run's first box, stopping at frame 0.
                for f in range(max(0, r_start - hold_frames), r_start):
                    if f not in track.detections:
                        track.held_boxes[f] = list(first_box)

                # Frames run_end + 1 .. run_end + hold hold the run's last box.
                for f in range(r_end + 1, r_end + hold_frames + 1):
                    if f not in track.detections:
                        track.held_boxes[f] = list(last_box)

    def get_active_redactions(self, frame_idx: int) -> List[List[int]]:
        """Retrieve bounding boxes of all tracks that must be redacted on a specific frame."""
        return [box for box, _ in self.get_active_redaction_targets(frame_idx)]

    def get_active_redaction_targets(self, frame_idx: int) -> List[RedactionTarget]:
        """Retrieve (box, label) tuples of all tracks that must be redacted on a specific frame."""
        targets: List[RedactionTarget] = []
        for track in self.tracks.values():
            if not track.redacted:
                continue
            if frame_idx in track.detections:
                targets.append((track.detections[frame_idx].box, track.label))
            elif frame_idx in track.held_boxes:
                targets.append((track.held_boxes[frame_idx], track.label))
        return targets

    def to_contract_summary(self, review_threshold: float = DEFAULT_REVIEW_THRESHOLD) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Export tracks and summary counts conforming 100% to Contract §3 B2."""
        tracks_summary: List[Dict[str, Any]] = []
        counts = {
            "faceTracks": 0,
            "plateTracks": 0,
            "whitelistedFaceTracks": 0,
            "whitelistedPlateTracks": 0,
            "redactedTracks": 0,
            "lowConfidenceTracks": 0,
        }

        for track_id in sorted(self.tracks.keys()):
            track = self.tracks[track_id]
            if not track.detections:
                continue

            sorted_frames = sorted(track.detections.keys())
            start_ms = track.detections[sorted_frames[0]].frame_ms
            end_ms = track.detections[sorted_frames[-1]].frame_ms

            confs = [d.confidence for d in track.detections.values() if not d.is_interpolated]
            if not confs:
                confs = [d.confidence for d in track.detections.values()]
            max_conf = round(float(np.max(confs)), 4) if confs else 0.0
            mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0

            if track.label == "face":
                counts["faceTracks"] += 1
                if track.whitelisted:
                    counts["whitelistedFaceTracks"] += 1
            elif track.label == "plate":
                counts["plateTracks"] += 1
                if track.whitelisted:
                    counts["whitelistedPlateTracks"] += 1

            if track.redacted:
                counts["redactedTracks"] += 1

            # A track counts toward lowConfidenceTracks only when its mean_conf is below review_threshold.
            # A brief dip must not flag a whole track; lowConfidenceRanges still captures localized drops.
            is_low_conf_track = bool(mean_conf < review_threshold)
            if is_low_conf_track:
                counts["lowConfidenceTracks"] += 1

            summary_item: Dict[str, Any] = {
                "trackId": track.track_id,
                "label": track.label,
                "startMs": start_ms,
                "endMs": end_ms,
                "maxConfidence": max_conf,
                "meanConfidence": mean_conf,
                "redacted": track.redacted,
                "whitelisted": track.whitelisted,
                "bestFrameMs": track.best_frame_ms,
                "box": track.best_box,
                "lowConfidenceRanges": track.low_confidence_ranges,
                "gapRanges": track.gap_ranges,
            }

            if track.similarity is not None:
                summary_item["similarity"] = round(track.similarity, 4)
            if track.whitelisted and track.whitelist_ref is not None:
                summary_item["whitelistRef"] = track.whitelist_ref
            if track.label == "plate" and track.plate_text is not None:
                summary_item["plateText"] = track.plate_text

            tracks_summary.append(summary_item)

        return tracks_summary, counts

    def to_track_boxes(self, tracks_summary: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Export the track list and per-frame boxes for tracks.json.gz (Contract §2B).

        The file is now where the full track list lives so the COMPLETED event stays small.
        Each entry copies the summary item from to_contract_summary and adds ``boxes``
        (detection plus held frames sorted by frame, with detections taking precedence),
        including whitelisted tracks so the user can toggle redaction in video-render.
        """
        tracks_data: List[Dict[str, Any]] = []
        for item in tracks_summary:
            track = self.tracks[item["trackId"]]
            frames = sorted(set(track.held_boxes.keys()) | set(track.detections.keys()))
            boxes: List[List[int]] = []
            for f in frames:
                if f in track.detections:
                    x1, y1, x2, y2 = track.detections[f].box
                else:
                    x1, y1, x2, y2 = track.held_boxes[f]
                boxes.append([f, int(x1), int(y1), int(x2), int(y2)])

            tracks_data.append({**item, "boxes": boxes})

        return {
            "version": TRACK_BOXES_VERSION,
            "fps": self.fps,
            "width": self.orig_w,
            "height": self.orig_h,
            "tracks": tracks_data,
        }


def is_sequential_continuation(
    box_first: List[int],
    box_second: List[int],
    seed_box: List[int],
    gap: int,
    max_gap_frames: int,
    near_gap_frames: int,
    min_dist_px: float,
) -> bool:
    """Check whether box_second sequentially continues box_first within the allowed time gap and distance."""
    if not (0 <= gap <= max_gap_frames):
        return False
    if _box_iou(box_first, box_second) >= INHERIT_MIN_IOU:
        return True
    dist = _box_center_dist(box_first, box_second)
    seed_size = max(seed_box[2] - seed_box[0], seed_box[3] - seed_box[1])
    allowed_dist = max(seed_size * INHERIT_CENTER_DIST_FACTOR, min_dist_px)
    return dist <= allowed_dist and gap <= near_gap_frames


def piece_continues_seed(
    seed: Track,
    candidate: Track,
    fps: float,
    min_dist_px: float,
) -> bool:
    """Decide whether candidate track continues seed track via Case A (follows), B (precedes), or C (overlaps)."""
    f_w = sorted(seed.detections.keys())
    min_w, max_w = f_w[0], f_w[-1]
    box_w_start = seed.detections[min_w].box
    box_w_end = seed.detections[max_w].box

    f_u = sorted(candidate.detections.keys())
    min_u, max_u = f_u[0], f_u[-1]
    box_u_start = candidate.detections[min_u].box
    box_u_end = candidate.detections[max_u].box

    max_gap_frames = frames_for_ms(fps, INHERIT_MAX_GAP_MS)
    near_gap_frames = frames_for_ms(fps, INHERIT_NEAR_GAP_MS)

    # Case A: candidate follows seed
    if is_sequential_continuation(
        box_first=box_w_end,
        box_second=box_u_start,
        seed_box=box_w_end,
        gap=min_u - max_w,
        max_gap_frames=max_gap_frames,
        near_gap_frames=near_gap_frames,
        min_dist_px=min_dist_px,
    ):
        return True

    # Case B: candidate precedes seed
    if is_sequential_continuation(
        box_first=box_u_end,
        box_second=box_w_start,
        seed_box=box_w_start,
        gap=min_w - max_u,
        max_gap_frames=max_gap_frames,
        near_gap_frames=near_gap_frames,
        min_dist_px=min_dist_px,
    ):
        return True

    # Case C: Overlapping or concurrent frames
    overlap_frames = frames_for_ms(fps, INHERIT_OVERLAP_MS)
    if abs(min_u - min_w) <= overlap_frames or abs(max_u - max_w) <= overlap_frames:
        common_f = max(min_u, min_w)
        if common_f in seed.detections and common_f in candidate.detections:
            iou = _box_iou(seed.detections[common_f].box, candidate.detections[common_f].box)
            if iou >= INHERIT_OVERLAP_MIN_IOU:
                return True

    return False


def inherit_whitelist(
    track_mgr: TrackManager,
    label: str,
    min_dist_px: float,
    is_blocked: Callable[[Track], bool],
) -> None:
    """Propagate whitelist exemption from directly matched seed tracks to contiguous pieces."""
    tracks = [t for t in track_mgr.tracks.values() if t.label == label and t.detections]
    seed_tracks = [t for t in tracks if t.whitelisted and t.inherited_from is None]
    if not seed_tracks:
        return

    for seed in seed_tracks:
        for candidate in tracks:
            if candidate.whitelisted or not candidate.detections:
                continue
            if is_blocked(candidate):
                continue
            if piece_continues_seed(
                seed=seed,
                candidate=candidate,
                fps=track_mgr.fps,
                min_dist_px=min_dist_px,
            ):
                candidate.whitelisted = True
                candidate.redacted = False
                candidate.inherited_from = seed.track_id
                if candidate.whitelist_ref is None and seed.whitelist_ref is not None:
                    candidate.whitelist_ref = seed.whitelist_ref
                if candidate.plate_text is None and seed.plate_text is not None:
                    candidate.plate_text = seed.plate_text
                logger.info(
                    f"Track {candidate.track_id} inherited WHITELIST from seed Track {seed.track_id}"
                )
